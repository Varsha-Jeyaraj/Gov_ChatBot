"""The To-Do checklist is shown in the user's language while the saved copy stays English."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from sqlalchemy.orm import sessionmaker

from backend.app import checklist_i18n
from backend.app.checklist_engine import ChecklistEngine, WorkflowRegistry
from backend.app.domain_registry import DomainRegistry
from backend.rag.db import build_engine, init_db


def _no_gemini():
    """Keep tests offline: any translation not stored in the pack falls back to English."""
    return mock.patch.object(checklist_i18n, "is_gemini_configured", return_value=False)


class TestChecklistI18n(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.engine = build_engine(f"sqlite:///{Path(self.tmp_dir.name) / 'i18n.db'}")
        init_db(self.engine)
        self.db = sessionmaker(bind=self.engine, future=True)()
        self.registry = WorkflowRegistry(DomainRegistry(use_db=False))
        self.checklists = ChecklistEngine(self.registry)
        self.birth = self.registry.get("birth_process")
        checklist_i18n._cache.clear()

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _turn(self, text: str, language: str, sid: str = "s1"):
        return self.checklists.process_turn(
            self.db, session_id=sid, user_text=text, language=language, domain_hint="birth_process"
        )

    def test_built_in_packs_store_up_to_date_translations(self):
        for wf_id in ("birth_process", "death_process", "marriage_process"):
            pack = self.registry.get(wf_id)
            for lang in ("si", "ta"):
                for pid in pack["pathways"]:
                    src = checklist_i18n.pathway_source(pack, pid)
                    entry = pack["i18n"][lang][f"pathway:{pid}"]
                    self.assertEqual(entry["source_hash"], checklist_i18n.source_hash(src), (wf_id, lang, pid))
                entry = pack["i18n"][lang]["quick_replies"]
                self.assertEqual(entry["source_hash"], checklist_i18n.source_hash(pack["quick_replies"]))

    def test_tamil_turn_shows_tamil_checklist_but_saves_english(self):
        with _no_gemini():
            _, _, triage, replies = self._turn("How do I register a birth?", "ta")
            self.assertEqual(replies, self.birth["i18n"]["ta"]["quick_replies"]["value"])

            shown, _, _, _ = self._turn("Born at Hospital", "ta")
            expected = self.birth["i18n"]["ta"]["pathway:hospital"]["value"]
            self.assertEqual(shown.language, "ta")
            self.assertEqual(shown.workflow_title, expected["workflow_title"])
            first = shown.steps[0]
            self.assertEqual(first.title, expected["steps"][first.step_id]["title"])
            self.assertEqual(first.required_docs, expected["steps"][first.step_id]["required_docs"])

            saved = self.checklists.load_session_state(self.db, "s1")
            self.assertEqual(saved.workflow_title, self.birth["workflow_title"])
            self.assertEqual(saved.language, "ta")

            # Striking still matches the English keywords, and the evidence note is localized
            struck_state, struck, _, _ = self._turn("I got the hospital report for the birth", "ta")
            self.assertIn("birth_hosp_report", struck)
            step = next(s for s in struck_state.steps if s.step_id == "birth_hosp_report")
            self.assertTrue(step.completed)
            self.assertEqual(step.evidence_note, "உரையாடல் மூலம் உறுதிப்படுத்தப்பட்டது")

            # Switching to English shows English again
            shown_en = self.checklists.load_display_state(self.db, "s1")
            self.assertEqual(shown_en.workflow_title, expected["workflow_title"])
            self._turn("thanks", "en")
            self.assertEqual(self.checklists.load_display_state(self.db, "s1").workflow_title, self.birth["workflow_title"])

    def test_manual_toggle_keeps_language(self):
        with _no_gemini():
            self._turn("Born at Hospital", "si")
            state = self.checklists.load_session_state(self.db, "s1")
            toggled = self.checklists.toggle_step(self.db, session_id="s1", step_id=state.steps[0].step_id, completed=True)
            self.assertEqual(toggled.language, "si")
            self.assertEqual(toggled.steps[0].evidence_note, "ඔබ විසින් සලකුණු කළා")
            self.assertEqual(toggled.workflow_title, self.birth["i18n"]["si"]["pathway:hospital"]["value"]["workflow_title"])

    def test_outdated_stored_translation_is_not_shown(self):
        pack = copy.deepcopy(self.birth)
        pack["pathways"]["hospital"]["steps"][0]["title"] = "Edited by an admin"
        state = self.checklists._build_state_from_pathway(pack, "hospital")
        state.language = "ta"
        with _no_gemini():
            shown = checklist_i18n.localize_state(state, pack)
        self.assertEqual(shown.steps[0].title, "Edited by an admin")
        self.assertEqual(shown.workflow_title, pack["workflow_title"])

    def test_on_demand_translation_is_validated_and_cached(self):
        pack = copy.deepcopy(self.birth)
        pack.pop("i18n")
        src = checklist_i18n.pathway_source(pack, "home")
        good = copy.deepcopy(src)
        good["workflow_title"] = "TA title"
        for s in good["steps"].values():
            s["title"] = "TA " + s["title"]
        state = self.checklists._build_state_from_pathway(pack, "home")
        state.language = "ta"
        with mock.patch.object(checklist_i18n, "translate_with_gemini", return_value=good) as tr:
            checklist_i18n.localize_state(state, pack)
            shown = checklist_i18n.localize_state(state, pack)
        self.assertEqual(tr.call_count, 1)
        self.assertEqual(shown.workflow_title, "TA title")
        self.assertTrue(shown.steps[0].title.startswith("TA "))

        bad = copy.deepcopy(good)
        bad["steps"].popitem()  # a step missing: the result is rejected
        self.assertFalse(checklist_i18n._shape_matches(src, bad))

    def test_struck_notice_languages(self):
        self.assertIn("1 step", checklist_i18n.struck_notice("en", 1))
        self.assertIn("2 படி", checklist_i18n.struck_notice("ta", 2))
        self.assertIn("පියවර 3", checklist_i18n.struck_notice("si", 3))


if __name__ == "__main__":
    unittest.main()
