"""A new civic service must need only data: sources + (optional) a domain pack - no code changes."""

import os
from pathlib import Path
import tempfile
import unittest

os.environ["EMBEDDING_BACKEND"] = "hash-fallback"
os.environ["DISABLE_SCHEDULER"] = "true"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-bytes-long"

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.agents.intake_agent import analyze_user_input
from backend.app.domain_registry import get_domain_registry, validate_pack
from backend.app.main import create_app
from backend.rag.db import build_engine, get_db, init_db
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.ingestion_service import ingest_markdown_source

# Fictional service used only as test data.
DEMO_PACK = {
    "workflow_title": "Demo Fishing Permit",
    "domain": "demo_permit",
    "description": "Applying for a demo fishing permit.",
    "starter_prompt": "Fishing permit help",
    "trigger_keywords": ["fishing permit", "boat licence", "fp1"],
    "context_keywords": ["form fp1"],
    "triage_question": {"en": "Is this for a **new** permit or a **renewal**?"},
    "quick_replies": ["New permit", "Renewal"],
    "default_pathway": "new_permit",
    "pathways": {
        "new_permit": {
            "pathway_id": "new_permit",
            "pathway_label": "New Fishing Permit",
            "detect_keywords": ["new permit", "first time"],
            "steps": [
                {
                    "step_id": "fp_submit_form",
                    "title": "Submit Form FP1",
                    "description": "Submit Form FP1 to the fisheries office.",
                    "strike_doc_types": ["FORM_FP1"],
                    "strike_keywords": ["submitted fp1"],
                }
            ],
        }
    },
    "documents": [
        {
            "doc_type": "FORM_FP1",
            "label": "Fishing permit application (Form FP1)",
            "cues": ["fp1", "fishing permit application"],
            "infer_pathway": "new_permit",
            "missing_field_rules": [
                {"pattern": r"applicant\s+signature\s*[:\-]?\s*(?:\[\s*missing\s*\]|missing|blank)", "label": "Applicant signature missing"}
            ],
        }
    ],
}


class TestDataDrivenDomains(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.engine = build_engine(f"sqlite:///{Path(self.tmp_dir.name) / 'domains.db'}")
        init_db(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine, future=True)
        self.indexer = QdrantCloudIndexer()
        self.glossary_path = Path(self.tmp_dir.name) / "phonetic_aliases.json"

        app = create_app(indexer=self.indexer, enable_scheduler=False)

        def override_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_db
        self.client = TestClient(app)
        token = self.client.post(
            "/api/v1/admin/login", json={"email": "admin@lankacivic.lk", "password": "admin123"}
        ).json()["access_token"]
        self.auth = {"Authorization": f"Bearer {token}"}

    def tearDown(self) -> None:
        registry = get_domain_registry()
        registry._bind = None  # stop pointing the shared registry at this temp DB
        registry.reload()
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _ingest(self, source_id: str, domain: str, title: str, text: str) -> None:
        db = self.SessionLocal()
        try:
            ingest_markdown_source(
                db, self.indexer, source_id=source_id, url=f"https://example.gov.lk/{source_id}",
                title=title, department="Demo Department", domain=domain, language="en",
                doc_type="html", markdown_text=text, glossary_path=self.glossary_path,
            )
        finally:
            db.close()

    def test_admin_uploaded_pack_drives_routing_triage_and_documents(self):
        self._ingest("src_fp", "demo_permit", "Fishing Permits", "# Fishing Permit\nSubmit Form FP1 at the fisheries office.")

        put = self.client.put("/api/v1/admin/workflows/demo_permit", json=DEMO_PACK, headers=self.auth)
        self.assertEqual(put.status_code, 200, put.text)

        domains = {d["domain"]: d for d in self.client.get("/api/v1/admin/domains", headers=self.auth).json()}
        self.assertTrue(domains["demo_permit"]["has_checklist"])
        self.assertEqual(domains["demo_permit"]["pack_origin"], "admin")
        self.assertEqual(domains["demo_permit"]["source_count"], 1)
        self.assertIn("death_process", domains)  # file packs still loaded

        # Sub-agent 1 routes the new domain; death routing is unaffected
        self.assertEqual(analyze_user_input("How do I get a fishing permit?").domain_hint, "demo_permit")
        self.assertEqual(analyze_user_input("my father died at home").domain_hint, "death_process")

        # Greeting offers the new service
        greet = self.client.post("/api/v1/plugin/sessions").json()
        self.assertIn("Fishing permit help", greet["quick_replies"])

        # Chat triggers the new pack's triage, then the pathway checklist
        sid = greet["session_id"]
        t1 = self.client.post("/api/v1/plugin/chat", json={"session_id": sid, "message": "How do I get a fishing permit?", "language": "en"}).json()
        self.assertEqual(t1["quick_replies"], ["New permit", "Renewal"])
        t2 = self.client.post("/api/v1/plugin/chat", json={"session_id": sid, "message": "It is a new permit for a fishing permit", "language": "en"}).json()
        self.assertEqual(t2["checklist_state"]["workflow_id"], "demo_permit")
        self.assertEqual(t2["checklist_state"]["pathway_id"], "new_permit")

        # Document upload: classified from the pack's cues, pathway inferred, missing field flagged
        sid2 = self.client.post("/api/v1/plugin/sessions").json()["session_id"]
        doc = self.client.post(
            "/api/v1/plugin/documents/analyze",
            data={"session_id": sid2},
            files={"file": ("fp1.txt", b"Form FP1\nApplicant signature: [missing]\n", "text/plain")},
        ).json()
        self.assertEqual(doc["detected_doc_type"], "FORM_FP1")
        self.assertEqual(doc["checklist_state"]["workflow_id"], "demo_permit")
        self.assertIn("fp_submit_form", doc["newly_struck_items"])
        self.assertIn("Applicant signature missing", doc["missing_fields"])

        # Switching service mid-session starts that service's checklist
        t3 = self.client.post("/api/v1/plugin/chat", json={"session_id": sid, "message": "Also my grandfather died at hospital", "language": "en"}).json()
        self.assertEqual(t3["checklist_state"]["workflow_id"], "death_process")

        # Deleting the admin pack removes the checklist but keeps the source-backed domain
        self.assertEqual(self.client.delete("/api/v1/admin/workflows/demo_permit", headers=self.auth).status_code, 200)
        domains = {d["domain"]: d for d in self.client.get("/api/v1/admin/domains", headers=self.auth).json()}
        self.assertFalse(domains["demo_permit"]["has_checklist"])

    def test_sources_alone_make_a_domain_routable(self):
        self._ingest("src_visa", "tourist_visa", "Tourist Visa", "# Tourist Visa\nApply online for an ETA before travel.")
        self.client.get("/api/v1/admin/domains", headers=self.auth)  # admin refresh (also happens on ingest via admin API)
        self.assertEqual(analyze_user_input("how do I apply for a tourist visa").domain_hint, "tourist_visa")
        sid = self.client.post("/api/v1/plugin/sessions").json()["session_id"]
        resp = self.client.post("/api/v1/plugin/chat", json={"session_id": sid, "message": "how do I apply for a tourist visa", "language": "en"}).json()
        self.assertIn("ETA", resp["answer_markdown"])
        self.assertIsNone(resp["checklist_state"])

    def test_birth_and_marriage_packs(self):
        # Routing across the three RGD services, in English, SinGlish, Sinhala and Tamil
        cases = {
            "how do I register my baby's birth": "birth_process",
            "babawa ipaduna, uppanna ganna ona": "birth_process",
            "உங்கள் குழந்தை பிறந்தது பதிவு செய்வது எப்படி": "birth_process",
            "how to register a marriage": "marriage_process",
            "kasaada liyapadinchi karanna": "marriage_process",
            "திருமணம் பதிவு செய்வது எப்படி": "marriage_process",
            "my father died at home": "death_process",
        }
        for text, domain in cases.items():
            self.assertEqual(analyze_user_input(text).domain_hint, domain, text)

        # Birth: triage -> hospital pathway -> strike by chat confirmation
        sid = self.client.post("/api/v1/plugin/sessions").json()["session_id"]
        t1 = self.client.post("/api/v1/plugin/chat", json={"session_id": sid, "message": "How do I register my baby's birth?", "language": "en"}).json()
        self.assertIn("Born at Hospital", t1["quick_replies"])
        t2 = self.client.post("/api/v1/plugin/chat", json={"session_id": sid, "message": "Born at Hospital", "language": "en"}).json()
        self.assertEqual(t2["checklist_state"]["workflow_id"], "birth_process")
        self.assertEqual(t2["checklist_state"]["pathway_id"], "hospital")
        t3 = self.client.post("/api/v1/plugin/chat", json={"session_id": sid, "message": "I got the hospital report for the birth", "language": "en"}).json()
        self.assertIn("birth_hosp_report", t3["newly_struck_items"])

        # Birth: a late-registration declaration infers the late pathway on a fresh session
        sid_b6 = self.client.post("/api/v1/plugin/sessions").json()["session_id"]
        b6 = self.client.post(
            "/api/v1/plugin/documents/analyze", data={"session_id": sid_b6},
            files={"file": ("b6.txt", b"Form B6 Declaration for a Birth Registration after three months", "text/plain")},
        ).json()
        self.assertEqual(b6["detected_doc_type"], "FORM_B6")
        self.assertEqual(b6["checklist_state"]["pathway_id"], "late_registration")
        self.assertIn("late_submit_declaration", b6["newly_struck_items"])

        # Marriage: notice of marriage with no certification is flagged; Kandyan notice picks Kandyan
        sid_m = self.client.post("/api/v1/plugin/sessions").json()["session_id"]
        b100 = self.client.post(
            "/api/v1/plugin/documents/analyze", data={"session_id": sid_m},
            files={"file": ("notice.txt", b"Notice of Marriage (Form B100)\nCertified by: ____\n", "text/plain")},
        ).json()
        self.assertEqual(b100["detected_doc_type"], "FORM_B100")
        self.assertEqual(b100["checklist_state"]["pathway_id"], "general")
        self.assertIn("gen_notice", b100["newly_struck_items"])
        self.assertIn("Notice not certified (Registrar / JP / Notary / Minister)", b100["missing_fields"])

        sid_k = self.client.post("/api/v1/plugin/sessions").json()["session_id"]
        c3 = self.client.post(
            "/api/v1/plugin/documents/analyze", data={"session_id": sid_k},
            files={"file": ("c3.txt", b"Form C3 Notice of Kandyan Marriage", "text/plain")},
        ).json()
        self.assertEqual(c3["checklist_state"]["pathway_id"], "kandyan")

        # Death documents still resolve to the death workflow (no cross-domain code collisions)
        sid_d = self.client.post("/api/v1/plugin/sessions").json()["session_id"]
        b63a = self.client.post(
            "/api/v1/plugin/documents/analyze", data={"session_id": sid_d},
            files={"file": ("b63a.txt", b"Form B63a application for certified copy", "text/plain")},
        ).json()
        self.assertEqual(b63a["detected_doc_type"], "FORM_B63A")
        self.assertEqual(b63a["checklist_state"]["workflow_id"], "death_process")

        greet = self.client.post("/api/v1/plugin/sessions").json()
        for prompt in ("Birth registration process", "Death registration process", "Marriage registration process"):
            self.assertIn(prompt, greet["quick_replies"])

    def test_invalid_pack_is_rejected(self):
        bad = {**DEMO_PACK, "default_pathway": "does_not_exist"}
        resp = self.client.put("/api/v1/admin/workflows/demo_bad", json=bad, headers=self.auth)
        self.assertEqual(resp.status_code, 422)
        with self.assertRaises(ValueError):
            validate_pack({"workflow_id": "x", "workflow_title": "X", "documents": [{"doc_type": "A", "missing_field_rules": [{"pattern": "(", "label": "l"}]}]})


if __name__ == "__main__":
    unittest.main()
