"""Generic data-driven workflow & auto-strike To-Do checklist engine."""

import json
from pathlib import Path
from typing import Dict, List, Literal, Optional

from sqlalchemy.orm import Session

from backend.app.schemas import ChecklistState, ChecklistStep
from backend.rag.db import SessionChecklistModel, utc_now

DEFAULT_WORKFLOWS_DIR = Path("data/workflows")


class WorkflowRegistry:
    """Loads interactive workflow packs (e.g., death_process.json) from disk without hardcoding."""

    def __init__(self, workflows_dir: Path = DEFAULT_WORKFLOWS_DIR):
        self.workflows_dir = workflows_dir
        self._workflows: Dict[str, dict] = {}
        self.reload()

    def reload(self) -> None:
        self._workflows.clear()
        if not self.workflows_dir.exists():
            return
        for path in sorted(self.workflows_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            wf_id = data.get("workflow_id")
            if wf_id:
                self._workflows[wf_id] = data

    def match_workflow(self, text: str, domain_hint: Optional[str] = None) -> Optional[dict]:
        """Find a matching interactive workflow pack by domain hint or trigger keywords."""
        if domain_hint and domain_hint in self._workflows:
            return self._workflows[domain_hint]
        lowered = text.lower()
        for wf in self._workflows.values():
            if any(kw in lowered for kw in wf.get("trigger_keywords", [])):
                return wf
        return None

    def get(self, workflow_id: str) -> Optional[dict]:
        return self._workflows.get(workflow_id)


class ChecklistEngine:
    """Manages session triage, pathway selection, and automatic checklist striking."""

    def __init__(self, registry: Optional[WorkflowRegistry] = None):
        self.registry = registry or WorkflowRegistry()

    def load_session_state(self, db: Session, session_id: str) -> Optional[ChecklistState]:
        row = db.query(SessionChecklistModel).filter(SessionChecklistModel.session_id == session_id).first()
        if not row or not row.state_json or row.state_json == "{}":
            return None
        return ChecklistState.model_validate_json(row.state_json)

    def save_session_state(self, db: Session, session_id: str, state: ChecklistState) -> ChecklistState:
        state.completed_count = sum(1 for s in state.steps if s.completed)
        state.total_count = len(state.steps)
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
            if any(kw in lowered for kw in pdef.get("detect_keywords", [])):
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
        wf = self.registry.get(state.workflow_id) if state else self.registry.match_workflow(user_text, domain_hint)
        if not wf:
            return None, [], None, []

        detected_pathway = self._detect_pathway(wf, user_text)
        if detected_pathway and (state is None or state.pathway_id != detected_pathway):
            state = self._build_state_from_pathway(wf, detected_pathway)

        if state is None:
            triage_map = wf.get("triage_question", {})
            triage_msg = triage_map.get(language) or triage_map.get("en")
            return None, [], triage_msg, wf.get("quick_replies", [])

        # Strike any step matched by user confirmation keywords
        pdef = wf.get("pathways", {}).get(state.pathway_id or "", {})
        kw_by_step = {s["step_id"]: s.get("strike_keywords", []) for s in pdef.get("steps", [])}
        lowered = user_text.lower()
        newly_struck: List[str] = []

        for step in state.steps:
            if step.completed:
                continue
            if any(kw in lowered for kw in kw_by_step.get(step.step_id, [])):
                step.completed = True
                step.completed_via = source_channel
                step.evidence_note = f"Confirmed via {source_channel}"
                newly_struck.append(step.step_id)

        saved = self.save_session_state(db, session_id, state)
        return saved, newly_struck, None, []

    def strike_by_document(
        self,
        db: Session,
        *,
        session_id: str,
        detected_doc_type: str,
        summary_note: str,
    ) -> tuple[Optional[ChecklistState], List[str]]:
        """Auto-strike checklist steps matching an uploaded document type (e.g., FORM_B33)."""
        state = self.load_session_state(db, session_id)
        doc_upper = detected_doc_type.upper()

        # Infer pathway automatically if user uploads Form B33 / B18 / GN Report / CR2 before answering triage
        if state is None:
            if doc_upper == "UNKNOWN":
                return None, []
            wf = self.registry.get("death_process")
            if not wf:
                return None, []
            inferred_pathway = (
                "hospital"
                if doc_upper == "FORM_B33"
                else ("sudden_inquest" if doc_upper in ("FORM_B18", "JMO_REPORT", "POLICE_REPORT") else "home_natural")
            )
            state = self._build_state_from_pathway(wf, inferred_pathway)

        wf = self.registry.get(state.workflow_id)
        if not wf:
            return state, []

        pdef = wf.get("pathways", {}).get(state.pathway_id or "", {})
        doc_types_by_step = {s["step_id"]: s.get("strike_doc_types", []) for s in pdef.get("steps", [])}

        newly_struck: List[str] = []
        for step in state.steps:
            if not step.completed and doc_upper in doc_types_by_step.get(step.step_id, []):
                step.completed = True
                step.completed_via = "document"
                step.evidence_note = f"Verified via uploaded {doc_upper}: {summary_note}"[:160]
                newly_struck.append(step.step_id)

        saved = self.save_session_state(db, session_id, state)
        return saved, newly_struck

    def toggle_step(self, db: Session, *, session_id: str, step_id: str, completed: bool) -> Optional[ChecklistState]:
        state = self.load_session_state(db, session_id)
        if not state:
            return None
        for step in state.steps:
            if step.step_id == step_id:
                step.completed = completed
                step.completed_via = "manual" if completed else None
                step.evidence_note = "Manually checked by user" if completed else None
        return self.save_session_state(db, session_id, state)
