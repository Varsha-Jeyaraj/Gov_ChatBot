"""End-to-end automated unit & integration tests (compatible with unittest and pytest)."""

import asyncio
from datetime import datetime
import os
from pathlib import Path
import tempfile
import unittest
from zoneinfo import ZoneInfo

os.environ["EMBEDDING_BACKEND"] = "hash-fallback"
os.environ["DISABLE_SCHEDULER"] = "true"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-bytes-long"

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.agents.intake_agent import analyze_user_input
from backend.app.agents.output_agent import synthesize_empathetic_answer
from backend.app.main import create_app
from backend.rag.db import Base, FactChangelogModel, SourceRecord, build_engine, get_db, init_db
from backend.rag.guardrails import check_pre_gen_pii, validate_output_urls
from backend.rag.indexer import QdrantCloudIndexer, collection_for_language
from backend.rag.ingestion_service import ingest_markdown_source
from backend.rag.retriever import HybridRetrieverAgent
from backend.rag.sync_scheduler import build_weekday_cron_trigger, run_incremental_sync
from pipeline.normalizer_text import unicode_category_tokens


class TestLankaCivicRAG(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test.db"
        self.engine = build_engine(f"sqlite:///{self.db_path}")
        init_db(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine, future=True)
        self.indexer = QdrantCloudIndexer()
        self.glossary_path = Path(self.tmp_dir.name) / "phonetic_aliases.json"

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def test_unicode_sinhala_zwj_normalization_and_tokenization(self):
        tokens_zwj = unicode_category_tokens("ශ්‍රී ලංකා මරණ සහතිකය")
        tokens_no_zwj = unicode_category_tokens("ශ්රී ලංකා මරණ සහතිකය")
        self.assertEqual(tokens_zwj, tokens_no_zwj)
        self.assertEqual(len(tokens_zwj), 4)

    def test_language_isolated_collections_and_proxy_pointer_retrieval(self):
        db = self.SessionLocal()
        try:
            res_en = ingest_markdown_source(
                db,
                self.indexer,
                source_id="src_en_death",
                url="https://www.rgd.gov.lk/death-en",
                title="RGD Death Process",
                department="Registrar General's Department",
                domain="death_process",
                language="en",
                doc_type="html",
                markdown_text=(
                    "# Home Natural Death\n"
                    "Notify the Grama Niladhari within 7 days. File Form CR2 within 3 months free of charge.\n\n"
                    "# Hospital Death\n"
                    "Obtain Form B33 Medical Certificate of Cause of Death from the attending doctor."
                ),
                glossary_path=self.glossary_path,
            )
            res_si = ingest_markdown_source(
                db,
                self.indexer,
                source_id="src_si_death",
                url="https://www.gic.gov.lk/death-si",
                title="මරණ සහතිකය ලබා ගැනීම",
                department="GIC",
                domain="death_process",
                language="si",
                doc_type="html",
                markdown_text="# නිවසේදී සිදුවන මරණ\nදින 7ක් ඇතුළත ග්‍රාම නිලධාරී දැනුවත් කරන්න. මාස 3ක් ඇතුළත CR2 නොමිලේ.",
                glossary_path=self.glossary_path,
            )

            self.assertEqual(res_en.collection_name, "civic_en")
            self.assertEqual(res_si.collection_name, "civic_si")
            self.assertEqual(collection_for_language("ta"), "civic_ta")

            retriever = HybridRetrieverAgent(self.indexer.client)
            sections, conf = retriever.retrieve(
                db,
                queries_by_lang={
                    "en": "Grama Niladhari 7 days home death",
                    "si": "ග්‍රාම නිලධාරී දින 7",
                    "ta": "",
                },
                primary_language="si",
                domain_filter="death_process",
                top_k=4,
            )
            self.assertGreaterEqual(len(sections), 1)
            self.assertIn(conf, ("high", "medium"))
            self.assertTrue(any("7" in s.full_markdown for s in sections))
        finally:
            db.close()

    def test_weekday_cron_skips_weekends_and_fact_diff_supersedes(self):
        trigger = build_weekday_cron_trigger(hour=2, minute=0, tz="Asia/Colombo")
        tz = ZoneInfo("Asia/Colombo")
        # Friday 2026-12-04 03:00 -> next fire must be Monday 2026-12-07 02:00 (skipping Sat/Sun)
        friday_after = datetime(2026, 12, 4, 3, 0, tzinfo=tz)
        next_fire = trigger.get_next_fire_time(None, friday_after)
        self.assertIsNotNone(next_fire)
        self.assertEqual(next_fire.weekday(), 0)  # Monday
        self.assertEqual(next_fire.day, 7)

        db = self.SessionLocal()
        try:
            ingest_markdown_source(
                db,
                self.indexer,
                source_id="src_fee",
                url="https://www.rgd.gov.lk/fees",
                title="RGD Fees",
                department="RGD",
                domain="death_process",
                language="en",
                doc_type="html",
                markdown_text="# Fees\nLate death registration fee is Rs. 150 after 3 months.",
                glossary_path=self.glossary_path,
            )

            # Layout-only tweak -> should NOT create fact_changelog
            stats_noop = asyncio.run(
                run_incremental_sync(
                    db,
                    self.indexer,
                    simulated_override={
                        "source_id": "src_fee",
                        "new_markdown": "# Fees\n\nLate death registration fee is Rs. 150 after 3 months.",
                    },
                )
            )
            self.assertEqual(stats_noop["docs_fact_updated"], 0)
            self.assertEqual(db.query(FactChangelogModel).count(), 0)

            # Actual fee change -> MUST update Qdrant, mark old superseded, and log changelog
            stats_changed = asyncio.run(
                run_incremental_sync(
                    db,
                    self.indexer,
                    simulated_override={
                        "source_id": "src_fee",
                        "new_markdown": "# Fees\nLate death registration fee is Rs. 500 after 3 months.",
                    },
                )
            )
            self.assertEqual(stats_changed["docs_fact_updated"], 1)
            self.assertEqual(db.query(FactChangelogModel).count(), 1)
        finally:
            db.close()

    def test_intake_subagent_pronunciation_emotion_and_guardrails(self):
        pii_hit, pii_types = check_pre_gen_pii("My father's NIC is 196512345678 and phone 0771234567")
        self.assertTrue(pii_hit)
        self.assertIn("NIC", pii_types)
        self.assertIn("PHONE", pii_types)

        intake = analyze_user_input(
            "mage thaththa gedara nathi una, grama sevaka lagata yanna onada?",
            preferred_language="auto",
        )
        self.assertFalse(intake.pii_blocked)
        self.assertEqual(intake.detected_language, "si")
        self.assertEqual(intake.detected_emotion, "grieving_distressed")
        self.assertIn("Grama Niladhari", intake.normalized_queries.canonical_terms)

        sanitized, removed = validate_output_urls(
            "Check https://www.rgd.gov.lk/forms and https://fake-site.example/bad",
            ["https://www.rgd.gov.lk"],
        )
        self.assertIn("https://www.rgd.gov.lk/forms", sanitized)
        self.assertEqual(removed, ["https://fake-site.example/bad"])

    def test_fastapi_e2e_death_checklist_autostrike_and_admin_new_domain(self):
        app = create_app(indexer=self.indexer, enable_scheduler=False)

        def override_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_db
        # Ensure startup seed uses test DB
        db = self.SessionLocal()
        try:
            ingest_markdown_source(
                db,
                self.indexer,
                source_id="src_death_api",
                url="https://www.rgd.gov.lk/death",
                title="RGD Death Registration",
                department="RGD",
                domain="death_process",
                language="en",
                doc_type="html",
                markdown_text=(
                    "# Home Death\nNotify Grama Niladhari within 7 days and file Form CR2 within 3 months free.\n"
                    "# Hospital Death\nHospital doctor issues Form B33."
                ),
                glossary_path=self.glossary_path,
            )
            from backend.app.admin_routes import ensure_default_admin

            ensure_default_admin(db)
        finally:
            db.close()

        client = TestClient(app)

        # 1. Create session & ask grieving home-death question
        sess_resp = client.post("/api/v1/plugin/sessions", json={"user_id": "browser_a"}).json()
        sid = sess_resp["session_id"]

        chat1 = client.post(
            "/api/v1/plugin/chat",
            json={"session_id": sid, "message": "My father passed away at home", "language": "en"},
        )
        self.assertEqual(chat1.status_code, 200)
        body1 = chat1.json()
        self.assertEqual(body1["detected_emotion"], "grieving_distressed")
        self.assertEqual(body1["checklist_state"]["pathway_id"], "home_natural")
        self.assertEqual(body1["checklist_state"]["completed_count"], 0)

        # 2. Confirm GN step via chat -> auto-strikes home_notify_gn
        chat2 = client.post(
            "/api/v1/plugin/chat",
            json={"session_id": sid, "message": "We already informed the Grama Niladhari", "language": "en"},
        )
        body2 = chat2.json()
        self.assertIn("home_notify_gn", body2["newly_struck_items"])
        self.assertEqual(body2["checklist_state"]["completed_count"], 1)

        # 3. Upload Form B33 attachment on a fresh hospital session -> auto-strikes hosp_form_b33
        sid2 = client.post("/api/v1/plugin/sessions", json={"user_id": "browser_a"}).json()["session_id"]
        upload_resp = client.post(
            "/api/v1/plugin/documents/analyze",
            data={"session_id": sid2},
            files={"file": ("hospital_form_b33.txt", b"Medical Certificate of Cause of Death Form B33", "text/plain")},
        )
        self.assertEqual(upload_resp.status_code, 200)
        up_json = upload_resp.json()
        self.assertEqual(up_json["detected_doc_type"], "FORM_B33")
        self.assertIn("hosp_form_b33", up_json["newly_struck_items"])

        # 4. Admin Auth guard + dynamic new domain upload (Passport) -> immediately queryable!
        unauth = client.get("/api/v1/admin/sources")
        self.assertEqual(unauth.status_code, 401)

        login = client.post(
            "/api/v1/admin/login",
            json={"email": "admin@lankacivic.lk", "password": "admin123"},
        )
        self.assertEqual(login.status_code, 200)
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        admin_up = client.post(
            "/api/v1/admin/documents",
            headers=headers,
            data={"title": "Sri Lanka Passport Renewal", "department": "Immigration", "domain": "passport", "language": "en"},
            files={"file": ("passport_guide.md", b"# Passport Renewal\nSubmit K-35A form and pay Rs. 20000 for one-day service.", "text/markdown")},
        )
        self.assertEqual(admin_up.status_code, 200)

        passport_chat = client.post(
            "/api/v1/plugin/chat",
            json={"session_id": sid2, "message": "What is the fee for one-day passport renewal?", "language": "en"},
        )
        self.assertEqual(passport_chat.status_code, 200)
        self.assertIn("K-35A", passport_chat.json()["answer_markdown"])

        # 5. Multi-chat conversation history: list both chats and load full history for sid
        sessions_list = client.get("/api/v1/plugin/sessions", params={"user_id": "browser_a"})
        self.assertEqual(sessions_list.status_code, 200)
        ids = [s["session_id"] for s in sessions_list.json()]
        self.assertIn(sid, ids)
        self.assertIn(sid2, ids)

        # Privacy: another browser, or a request with no user_id, never sees these chats
        other_ids = [
            s["session_id"]
            for s in client.get("/api/v1/plugin/sessions", params={"user_id": "browser_b"}).json()
        ]
        self.assertNotIn(sid, other_ids)
        self.assertEqual(client.get("/api/v1/plugin/sessions").json(), [])

        hist = client.get(f"/api/v1/plugin/sessions/{sid}")
        self.assertEqual(hist.status_code, 200)
        hist_json = hist.json()
        self.assertEqual(len(hist_json["messages"]), 4)  # 2 user + 2 assistant messages
        self.assertEqual(hist_json["checklist_state"]["completed_count"], 1)


if __name__ == "__main__":
    unittest.main()
