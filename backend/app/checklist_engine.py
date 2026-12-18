"""Generic data-driven workflow & auto-strike To-Do checklist engine, extended by chat answers."""

import hashlib
from typing import Dict, List, Literal, Optional, Sequence
import uuid

from sqlalchemy.orm import Session

from backend.app.answer_checklist import apply_additions, extract_additions
from backend.app.checklist_i18n import localize_quick_replies, localize_state
from backend.app.domain_registry import DomainRegistry, count_hits, get_domain_registry
from backend.app.schemas import ChecklistState, ChecklistStep
from backend.rag.db import ChecklistModel, MessageChecklistModel, SessionChecklistModel, utc_now
from backend.rag.retriever import RetrievedSection


MAX_LISTS_IN_PROMPT = 6


class WorkflowRegistry:
    """Checklist view over the shared DomainRegistry (packs from data/workflows/ and the admin UI)."""

    def __init__(self, domains: Optional[DomainRegistry] = None):
        self.domains = domains or get_domain_registry()

    def reload(self) -> None:
        self.domains.reload()

    def match_workflow(self, text: str, domain_hint: Optional[str] = None) -> Optional[dict]:
        """Find the checklist pack for the domain hint, else the best keyword-matching domain."""
        domain = domain_hint or self.domains.detect_domain(text)
        pack = self.domains.pack_for_domain(domain)
        return pack if pack and pack.get("pathways") else None

    def get(self, workflow_id: str) -> Optional[dict]:
        return self.domains.get(workflow_id)


class ChecklistEngine:
    """Manages session triage, pathway selection, and automatic checklist striking."""

    def __init__(self, registry: Optional[WorkflowRegistry] = None):
        self.registry = registry or WorkflowRegistry()

    def load_session_state(self, db: Session, session_id: str) -> Optional[ChecklistState]:
        row = db.query(SessionChecklistModel).filter(SessionChecklistModel.session_id == session_id).first()
        if not row or not row.state_json or row.state_json == "{}":
            return None
        state = ChecklistState.model_validate_json(row.state_json)
        if not state.checklist_id:  # saved before lists had ids: derive a stable one
            state.checklist_id = f"cl_{hashlib.sha256(session_id.encode()).hexdigest()[:16]}"
        return state

    def load_lists(self, db: Session, session_id: str) -> List[ChecklistState]:
        """Every list of the session, oldest update first; the active one is always included."""
        rows = (
            db.query(ChecklistModel)
            .filter(ChecklistModel.session_id == session_id)
            .order_by(ChecklistModel.updated_at.asc())
            .all()
        )
        lists = [ChecklistState.model_validate_json(r.state_json) for r in rows]
        active = self.load_session_state(db, session_id)
        if active and active.checklist_id not in [cl.checklist_id for cl in lists]:
            lists.append(active)
        return lists

    def is_linked(self, db: Session, checklist_id: Optional[str]) -> bool:
        """Whether an earlier message already opens this list (False: it was created this turn)."""
        return (
            db.query(MessageChecklistModel).filter(MessageChecklistModel.checklist_id == checklist_id).first()
            is not None
        )

    def _save_list(self, db: Session, session_id: str, state: ChecklistState) -> None:
        """Save a list without making it the active one."""
        if not state.checklist_id:
            state.checklist_id = f"cl_{uuid.uuid4().hex[:16]}"
        state.completed_count = sum(1 for s in state.steps if s.completed)
        state.total_count = len(state.steps)
        db.merge(
            ChecklistModel(
                checklist_id=state.checklist_id,
                session_id=session_id,
                workflow_id=state.workflow_id,
                state_json=state.model_dump_json(),
                updated_at=utc_now(),
            )
        )
        db.commit()

    def load_display_state(self, db: Session, session_id: str) -> Optional[ChecklistState]:
        """The session's checklist as shown to the user (translated into its language)."""
        return self.display(self.load_session_state(db, session_id))

    def display(self, state: Optional[ChecklistState]) -> Optional[ChecklistState]:
        if state is None:
            return None
        return localize_state(state, self.registry.get(state.workflow_id))

    def save_session_state(self, db: Session, session_id: str, state: ChecklistState) -> ChecklistState:
        """Save a list and make it the session's active one."""
        self._save_list(db, session_id, state)
        row = db.query(SessionChecklistModel).filter(SessionChecklistModel.session_id == session_id).first()
        if not row:
            row = SessionChecklistModel(session_id=session_id)
        row.workflow_id = state.workflow_id
        row.pathway_id = state.pathway_id
        row.state_json = state.model_dump_json()
        row.updated_at = utc_now()
        db.merge(row)
        db.commit()
        return state

    def _detect_pathway(self, wf: dict, text: str) -> Optional[str]:
        lowered = text.lower()
        for pid, pdef in wf.get("pathways", {}).items():
            if count_hits(pdef.get("detect_keywords", []), lowered):
                return pid
        return None

    def _build_state_from_pathway(self, wf: dict, pathway_id: str) -> ChecklistState:
        pdef = wf["pathways"][pathway_id]
        steps = [
            ChecklistStep(
                step_id=s["step_id"],
                title=s["title"],
                description=s["description"],
                deadline_badge=s.get("deadline_badge"),
                required_docs=s.get("required_docs", []),
                completed=False,
            )
            for s in pdef.get("steps", [])
        ]
        return ChecklistState(
            workflow_id=wf["workflow_id"],
            workflow_title=wf["workflow_title"],
            pathway_id=pathway_id,
            pathway_label=pdef["pathway_label"],
            steps=steps,
            completed_count=0,
            total_count=len(steps),
        )

    def process_turn(
        self,
        db: Session,
        *,
        session_id: str,
        user_text: str,
        language: str = "en",
        domain_hint: Optional[str] = None,
        source_channel: Literal["chat", "voice"] = "chat",
    ) -> tuple[Optional[ChecklistState], List[str], Optional[str], List[str]]:
        """Update triage pathway, strike confirmed steps, and return triage prompt if needed."""
        state = self.load_session_state(db, session_id)
        wf = self.registry.get(state.workflow_id) if state else None
        # The user moved on to a different service in the same session: start that service's checklist.
        if domain_hint:
            hinted = self.registry.match_workflow(user_text, domain_hint)
            if hinted and (wf is None or hinted["workflow_id"] != wf["workflow_id"]):
                # Back to a matter this conversation already has a list for, or a new one
                earlier = [
                    cl for cl in self.load_lists(db, session_id) if cl.workflow_id == hinted["workflow_id"]
                ]
                wf, state = hinted, earlier[-1] if earlier else None
        if wf is None:
            wf = self.registry.match_workflow(user_text, domain_hint)
        if not wf:
            if state and language in ("en", "si", "ta") and state.language != language:
                state.language = language  # type: ignore[assignment]
                self.save_session_state(db, session_id, state)
            return self.display(state), [], None, []

        detected_pathway = self._detect_pathway(wf, user_text)
        if detected_pathway and (state is None or state.pathway_id != detected_pathway):
            before, state = state, self._build_state_from_pathway(wf, detected_pathway)
            if before:  # the pathway changed, not the matter: same list, same added steps
                state.checklist_id = before.checklist_id
                state.steps += [s for s in before.steps if s.added]

        if state is None:
            triage_map = wf.get("triage_question", {})
            triage_msg = triage_map.get(language) or triage_map.get("en")
            return None, [], triage_msg, localize_quick_replies(wf, language)

        if language in ("en", "si", "ta"):
            state.language = language  # type: ignore[assignment]

        # Strike any step matched by user confirmation keywords
        pdef = wf.get("pathways", {}).get(state.pathway_id or "", {})
        kw_by_step = {s["step_id"]: s.get("strike_keywords", []) for s in pdef.get("steps", [])}
        lowered = user_text.lower()
        newly_struck: List[str] = []

        for step in state.steps:
            if step.completed:
                continue
            if count_hits(kw_by_step.get(step.step_id, []), lowered):
                step.completed = True
                step.completed_via = source_channel
                step.evidence_note = f"Confirmed via {source_channel}"
                newly_struck.append(step.step_id)

        saved = self.save_session_state(db, session_id, state)
        return self.display(saved), newly_struck, None, []

    def extend_from_answer(
        self,
        db: Session,
        *,
        session_id: str,
        turn_state: Optional[ChecklistState],
        turn_struck: List[str],
        awaiting_triage: bool,
        user_message: str,
        answer_markdown: str,
        earlier_answers: Sequence[str],
        sections: Sequence[RetrievedSection],
        language: str,
        domain_hint: Optional[str],
        source_channel: Literal["chat", "voice"] = "chat",
    ) -> tuple[Optional[ChecklistState], List[str]]:
        """Pick (or start) the list this message belongs to and add the answer's missing actions.

        ``turn_state`` / ``turn_struck`` come from process_turn and are returned when Gemini is
        unavailable. Returns None when the message has no To-Do list.
        """
        active = self.load_session_state(db, session_id)
        lists = self.load_lists(db, session_id)[-MAX_LISTS_IN_PROMPT:]
        if active and active.checklist_id not in [cl.checklist_id for cl in lists]:
            lists.append(active)
        doc_types = {
            d["doc_type"]: d.get("label") or d["doc_type"] for _, d in self.registry.domains.document_specs()
        }
        additions = extract_additions(
            user_message=user_message,
            answer_markdown=answer_markdown,
            earlier_answers=earlier_answers,
            sections=sections,
            language=language,
            lists=lists,
            current_id=active.checklist_id if active else None,
            must_use_current=bool(turn_state) and not self.is_linked(db, turn_state.checklist_id),
            covered_ids=[
                cl.checklist_id for cl in lists if cl.pathway_id and self.registry.get(cl.workflow_id)
            ],
            document_types=doc_types,
        )
        if additions is None:
            return turn_state, turn_struck

        state = next((cl for cl in lists if cl.checklist_id == additions.list_id), None)
        if state is None:
            if not additions.added_steps or (awaiting_triage and additions.clarification_needed):
                return None, []  # nothing to do yet: the fixed steps come once the pathway is known
            pack = self.registry.match_workflow(user_message, domain_hint) if domain_hint else None
            translated = (additions.list_title_translated or "").strip()
            state = ChecklistState(
                workflow_id=pack["workflow_id"] if pack else (domain_hint or "general"),
                workflow_title=additions.list_title.strip() or "To-Do",
                title_translations={language: translated} if language != "en" and translated else {},
            )
        state.language = language  # type: ignore[assignment]
        struck = apply_additions(
            state, additions, language=language, channel=source_channel, document_types=doc_types
        )
        if turn_state and turn_state.checklist_id == state.checklist_id:
            struck = turn_struck + struck
        return self.display(self.save_session_state(db, session_id, state)), struck

    def _proof_types(self, state: ChecklistState) -> Dict[str, List[str]]:
        """Per step, the document types whose upload completes it."""
        pdef = (self.registry.get(state.workflow_id) or {}).get("pathways", {}).get(state.pathway_id or "", {})
        from_pack = {s["step_id"]: s.get("strike_doc_types", []) for s in pdef.get("steps", [])}
        return {s.step_id: from_pack.get(s.step_id, []) + s.strike_doc_types for s in state.steps}

    def _proves_open_step(self, state: ChecklistState, doc_type: str) -> bool:
        proof = self._proof_types(state)
        return any(not s.completed and doc_type in proof[s.step_id] for s in state.steps)

    def strike_by_document(
        self,
        db: Session,
        *,
        session_id: str,
        detected_doc_type: str,
        summary_note: str,
    ) -> tuple[Optional[ChecklistState], List[str]]:
        """Auto-strike checklist steps whose strike_doc_types include the uploaded document type."""
        doc_upper = detected_doc_type.upper()
        state = self.load_session_state(db, session_id)
        if state and not self._proves_open_step(state, doc_upper):
            # The document may belong to another matter of this conversation
            others = [cl for cl in self.load_lists(db, session_id) if self._proves_open_step(cl, doc_upper)]
            state = others[-1] if others else state

        # Infer workflow + pathway from the document itself if the user uploads before answering triage
        if state is None:
            if doc_upper == "UNKNOWN":
                return None, []
            wf, inferred_pathway = self.registry.domains.workflow_for_document(doc_upper)
            if not wf or not inferred_pathway:
                return None, []
            state = self._build_state_from_pathway(wf, inferred_pathway)

        proof = self._proof_types(state)
        newly_struck: List[str] = []
        for step in state.steps:
            if not step.completed and doc_upper in proof[step.step_id]:
                step.completed = True
                step.completed_via = "document"
                step.evidence_note = f"Verified via uploaded {doc_upper}: {summary_note}"[:160]
                newly_struck.append(step.step_id)

        saved = self.save_session_state(db, session_id, state)
        return self.display(saved), newly_struck

    def toggle_step(
        self, db: Session, *, session_id: str, step_id: str, completed: bool, checklist_id: Optional[str] = None
    ) -> Optional[ChecklistState]:
        """Tick or untick a step of any list in the session (default: the active one)."""
        active = self.load_session_state(db, session_id)
        state = active
        if checklist_id and not (active and active.checklist_id == checklist_id):
            state = next((cl for cl in self.load_lists(db, session_id) if cl.checklist_id == checklist_id), None)
        if not state:
            return None
        for step in state.steps:
            if step.step_id == step_id:
                step.completed = completed
                step.completed_via = "manual" if completed else None
                step.evidence_note = "Manually checked by user" if completed else None
        if active and state.checklist_id == active.checklist_id:
            self.save_session_state(db, session_id, state)
        else:
            self._save_list(db, session_id, state)  # ticking an older list does not change the topic
        return self.display(state)
