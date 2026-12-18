"""Chat answers extend the fixed To-Do checklist without altering it."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from sqlalchemy.orm import sessionmaker

from backend.app import answer_checklist, checklist_i18n
from backend.app.agents.intake_agent import _valid_needs
from backend.app.checklist_engine import ChecklistEngine, WorkflowRegistry
from backend.app.domain_registry import DomainRegistry
from backend.rag.db import MessageChecklistModel, build_engine, init_db
from backend.rag.retriever import HybridRetrieverAgent


def _step(title, **kw):
    return {"english": {"title": title, "required_docs": kw.pop("docs", [])}, **kw}


class TestAnswerChecklist(unittest.TestCase):
    def setUp(self) -> None:
        self.messages = 0
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.engine = build_engine(f"sqlite:///{Path(self.tmp_dir.name) / 'a.db'}")
        init_db(self.engine)
        self.db = sessionmaker(bind=self.engine, future=True)()
        self.checklists = ChecklistEngine(WorkflowRegistry(DomainRegistry(use_db=False)))

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _turn(self, text, reply, *, domain="death_process", language="en"):
        """One chat turn; ``reply`` is Gemini's JSON (None = Gemini fails)."""
        if reply is not None and "list_id" not in reply:
            active = self.checklists.load_session_state(self.db, "s")
            reply = {**reply, "list_id": active.checklist_id if active else "new"}
        state, struck, triage, _qr = self.checklists.process_turn(
            self.db, session_id="s", user_text=text, language=language, domain_hint=domain
        )
        client = mock.MagicMock()
        if reply is None:
            client.models.generate_content.side_effect = RuntimeError("quota")
        else:
            client.models.generate_content.return_value = SimpleNamespace(text=json.dumps(reply))
        with (
            mock.patch.object(answer_checklist, "is_gemini_configured", return_value=True),
            mock.patch.object(answer_checklist, "get_genai_client", return_value=client),
        ):
            shown, struck = self.checklists.extend_from_answer(
                self.db, session_id="s", turn_state=state, turn_struck=struck, awaiting_triage=bool(triage),
                user_message=text, answer_markdown="answer", earlier_answers=[], sections=[],
                language=language, domain_hint=domain,
            )
        if shown:  # what main.py does when it saves the assistant message
            self.messages += 1
            self.db.add(MessageChecklistModel(
                message_id=f"m{self.messages}", session_id="s", checklist_id=shown.checklist_id))
            self.db.commit()
        return shown, struck

    def _fixed_ids(self, pathway="hospital"):
        pack = self.checklists.registry.get("death_process")
        return [s["step_id"] for s in pack["pathways"][pathway]["steps"]]

    HOSPITAL = "My mother passed away in the hospital. She is a pensioner."

    def test_steps_are_inserted_and_fixed_steps_untouched(self):
        fixed = self._fixed_ids()
        state, struck = self._turn(self.HOSPITAL, {"added_steps": [
            _step("Report to the pension office", after_step_id=fixed[0]),
            _step("Apply for the pension", after_step_id=fixed[0], proof_doc_types=["FORM_B33", "MADE_UP"]),
            _step("Close the bank account", after_step_id="bogus"),
        ]})
        ids = [s.step_id for s in state.steps]
        self.assertEqual([i for i in ids if i in fixed], fixed)
        self.assertEqual([s.title for s in state.steps if s.added],
                         ["Report to the pension office", "Apply for the pension", "Close the bank account"])
        self.assertEqual([s.added for s in state.steps[:4]], [False, True, True, False])
        self.assertTrue(state.steps[-1].added)
        self.assertEqual(state.steps[2].strike_doc_types, ["FORM_B33"])
        self.assertEqual((state.total_count, struck), (len(fixed) + 3, []))

    def test_followup_in_domain_without_pack_appends_and_keeps_ticks(self):
        fixed = self._fixed_ids()
        self._turn(self.HOSPITAL, {})
        self.checklists.toggle_step(self.db, session_id="s", step_id=fixed[1], completed=True)
        reply = {"added_steps": [_step("Apply for W&OP")], "done_step_ids": [fixed[0]]}
        state, struck = self._turn("I have the form. And her pension?", reply, domain="pensions")
        self.assertEqual([s.step_id for s in state.steps if s.completed], fixed[:2])
        self.assertIn(fixed[0], struck)
        # The same step is not added twice.
        again, _ = self._turn("And her pension?", reply, domain="pensions")
        self.assertEqual(again.total_count, len(fixed) + 1)

    def test_nothing_to_add_or_gemini_failure_leaves_fixed_list(self):
        for reply in ({}, None):
            state, _ = self._turn(self.HOSPITAL, reply)
            self.assertEqual([s.step_id for s in state.steps], self._fixed_ids())

    def test_variant_of_a_fixed_step_is_dropped(self):
        state, _ = self._turn(self.HOSPITAL, {"added_steps": [
            _step("Submit Form CR02", part_of_covered_matter=True), _step("Apply for W&OP")]})
        self.assertEqual([s.title for s in state.steps if s.added], ["Apply for W&OP"])

    def test_pathway_change_keeps_added_steps(self):
        self._turn(self.HOSPITAL, {"added_steps": [_step("Apply for W&OP")]})
        state, _ = self._turn("Sorry, she passed away at home", {})
        self.assertEqual([s.step_id for s in state.steps if not s.added], self._fixed_ids("home_natural"))
        self.assertEqual([s.title for s in state.steps if s.added], ["Apply for W&OP"])

    def test_triage_comes_before_any_list(self):
        state, _ = self._turn("My mother died", {"clarification_needed": True, "added_steps": [_step("Apply for W&OP")]})
        self.assertIsNone(state)

    def test_service_without_pack_gets_a_list(self):
        state, _ = self._turn("How do I renew my passport?",
                              {"list_title": "Passport", "added_steps": [_step("Fill the form")]}, domain="passports")
        self.assertEqual((state.workflow_id, state.workflow_title, state.total_count), ("passports", "Passport", 1))

    PASSPORT = {"list_id": "new", "list_title": "Passport", "added_steps": [_step("Fill the form")]}

    def test_unrelated_question_gets_its_own_list_and_loses_nothing(self):
        death, _ = self._turn(self.HOSPITAL, {"added_steps": [_step("Apply for W&OP")]})
        self.checklists.toggle_step(self.db, session_id="s", step_id=self._fixed_ids()[0], completed=True)
        passport, _ = self._turn("How do I renew my passport?", self.PASSPORT, domain="passports")
        birth, _ = self._turn("Register my baby born in hospital", {}, domain="birth_process")
        saved = {cl.checklist_id: cl for cl in self.checklists.load_lists(self.db, "s")}
        self.assertEqual(set(saved), {death.checklist_id, passport.checklist_id, birth.checklist_id})
        self.assertEqual(len(saved), 3)
        self.assertEqual([s.step_id for s in saved[death.checklist_id].steps], [s.step_id for s in death.steps])
        self.assertEqual(saved[death.checklist_id].completed_count, 1)
        # Coming back to the first matter resumes its list, ticks included.
        again, _ = self._turn("What about amma's death certificate?", {"list_id": death.checklist_id})
        self.assertEqual((again.checklist_id, again.completed_count), (death.checklist_id, 1))

    def test_older_list_can_be_ticked_without_becoming_active(self):
        death, _ = self._turn(self.HOSPITAL, {})
        passport, _ = self._turn("passport?", self.PASSPORT, domain="passports")
        ticked = self.checklists.toggle_step(
            self.db, session_id="s", step_id=death.steps[0].step_id, completed=True, checklist_id=death.checklist_id
        )
        self.assertEqual((ticked.checklist_id, ticked.completed_count), (death.checklist_id, 1))
        self.assertEqual(self.checklists.load_session_state(self.db, "s").checklist_id, passport.checklist_id)
        # An uploaded document ticks the matter it belongs to.
        done, struck = self.checklists.strike_by_document(
            self.db, session_id="s", detected_doc_type="FORM_B33", summary_note="ok"
        )
        if struck:
            self.assertEqual(done.checklist_id, death.checklist_id)

    def test_unrelated_informational_question_has_no_list(self):
        self._turn(self.HOSPITAL, {})
        state, _ = self._turn("When do offices open?", {"list_id": "new"}, domain=None)
        self.assertIsNone(state)

    def test_document_upload_ticks_added_step(self):
        state, _ = self._turn("passport", {"added_steps": [_step("X", proof_doc_types=["FORM_B33"])]}, domain="passports")
        _, struck = self.checklists.strike_by_document(
            self.db, session_id="s", detected_doc_type="FORM_B33", summary_note="ok"
        )
        self.assertEqual(struck, [state.steps[0].step_id])

    def test_added_steps_follow_the_language(self):
        si = {"title": "විශ්‍රාම වැටුප", "required_docs": ["හැඳුනුම්පත"]}
        state, _ = self._turn(self.HOSPITAL, {"added_steps": [_step("Pension", docs=["NIC"], translated=si)]}, language="si")
        shown = next(s for s in state.steps if s.added)
        self.assertEqual((shown.title, shown.required_docs), (si["title"], si["required_docs"]))
        state, _ = self._turn("thanks", {}, language="en")
        self.assertEqual(next(s for s in state.steps if s.added).title, "Pension")
        ta = lambda src, _lang: {"workflow_title": "t", "steps": {k: {**v, "title": "ஓய்வூதியம்"} for k, v in src["steps"].items()}}
        with mock.patch.object(checklist_i18n, "translate_with_gemini", side_effect=ta):
            state, _ = self._turn("thanks", {}, language="ta")
        self.assertEqual(next(s for s in state.steps if s.added).title, "ஓய்வூதியம்")

    def test_every_need_gets_sources(self):
        retriever = HybridRetrieverAgent(client=None)
        sec = lambda node: SimpleNamespace(node_id=node)
        results = {
            "death": ([sec("d1"), sec("d2"), sec("d3"), sec("d4")], "high"),
            "pension": ([sec("d1"), sec("p1")], "medium"),
        }
        with mock.patch.object(retriever, "retrieve", side_effect=lambda _db, **kw: results[kw["queries_by_lang"]["en"]]):
            sections, conf = retriever.retrieve_needs(
                self.db, needs=[{"en": "death"}, {"en": "pension"}], primary_language="en"
            )
        self.assertEqual([s.node_id for s in sections], ["d1", "d2", "p1", "d3", "d4"])
        self.assertEqual(conf, "high")

    def test_needs_are_validated(self):
        self.assertEqual(_valid_needs([{"en": "only one"}]), [])
        self.assertEqual(_valid_needs("junk"), [])
        needs = _valid_needs([{"en": "a", "domain": "death_process"}, {"en": "b", "domain": "nope"}, {"si": "x"}])
        self.assertEqual([(n["en"], n["si"], n["domain"]) for n in needs], [("a", "a", "death_process"), ("b", "b", None)])


if __name__ == "__main__":
    unittest.main()
