"""Unit & integration tests for Backend B tasks (multi-turn memory, voice TTS/WS, Sub-Agent tuning, docs, security)."""

import base64
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

os.environ["EMBEDDING_BACKEND"] = "hash-fallback"
os.environ["DISABLE_SCHEDULER"] = "true"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-bytes-long"

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.agents.intake_agent import analyze_user_input
from backend.app.agents.output_agent import synthesize_empathetic_answer
from backend.app.doc_analyzer import classify_and_extract_attachment
from backend.app.main import create_app
from backend.app.voice_live import emotion_voice_style_hint, synthesize_speech_audio
from backend.rag.db import build_engine, get_db, init_db
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.ingestion_service import ingest_markdown_source
from backend.rag.retriever import RetrievedSection
from pipeline.ingest import FetchedContent


class TestBackendBFeatures(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_backend_b.db"
        self.engine = build_engine(f"sqlite:///{self.db_path}")
        init_db(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine, future=True)
        self.indexer = QdrantCloudIndexer()
        self.glossary_path = Path(self.tmp_dir.name) / "phonetic_aliases.json"

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _build_test_app_and_client(self):
        app = create_app(indexer=self.indexer, enable_scheduler=False)

        def override_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_db
        db = self.SessionLocal()
        try:
            ingest_markdown_source(
                db,
                self.indexer,
                source_id="src_death_b",
                url="https://www.rgd.gov.lk/death",
                title="RGD Death Registration",
                department="Registrar General's Department",
                domain="death_process",
                language="en",
                doc_type="html",
                markdown_text=(
                    "# Home Death Registration\n"
                    "Notify the Grama Niladhari within 7 days. Submit Form CR2 to the Divisional Registrar "
                    "of Births and Deaths at your Divisional Secretariat within 3 months free of charge.\n\n"
                    "# Hospital Death\n"
                    "Hospital Medical Officer issues Form B33. Submit Form B33 to the Hospital Registrar."
                ),
                glossary_path=self.glossary_path,
            )
            ingest_markdown_source(
                db,
                self.indexer,
                source_id="src_passport_b",
                url="https://www.immigration.gov.lk/passport",
                title="Sri Lanka Passport Renewal",
                department="Department of Immigration",
                domain="passport",
                language="en",
                doc_type="html",
                markdown_text=(
                    "# Passport Renewal\n"
                    "Submit Form K-35A at the Department of Immigration. "
                    "The fee for one-day passport renewal service is Rs. 20000."
                ),
                glossary_path=self.glossary_path,
            )
            from backend.app.admin_routes import ensure_default_admin

            ensure_default_admin(db)
        finally:
            db.close()

        return app, TestClient(app)

    def test_multiturn_followup_context_retention_and_session_isolation(self):
        _, client = self._build_test_app_and_client()

        # Session 1: Passport conversation -> follow-up "What is the fee for that?"
        sid_pass = client.post("/api/v1/plugin/sessions").json()["session_id"]
        turn1 = client.post(
            "/api/v1/plugin/chat",
            json={"session_id": sid_pass, "message": "How do I renew my Sri Lankan passport?", "language": "en"},
        )
        self.assertEqual(turn1.status_code, 200)
        self.assertIn("K-35A", turn1.json()["answer_markdown"])

        turn2 = client.post(
            "/api/v1/plugin/chat",
            json={"session_id": sid_pass, "message": "What is the fee for that?", "language": "en"},
        )
        self.assertEqual(turn2.status_code, 200)
        body2 = turn2.json()
        self.assertIn("20000", body2["answer_markdown"])
        self.assertIn("passport", body2["normalized_queries"]["en"].lower())

        # Session 2: Isolated death registration conversation -> follow-up "Which office do I take it to?"
        sid_death = client.post("/api/v1/plugin/sessions").json()["session_id"]
        d1 = client.post(
            "/api/v1/plugin/chat",
            json={"session_id": sid_death, "message": "My father passed away at home", "language": "en"},
        )
        self.assertEqual(d1.status_code, 200)
        self.assertEqual(d1.json()["checklist_state"]["pathway_id"], "home_natural")

        d2 = client.post(
            "/api/v1/plugin/chat",
            json={"session_id": sid_death, "message": "Which office do I take it to?", "language": "en"},
        )
        self.assertEqual(d2.status_code, 200)
        d2_json = d2.json()
        self.assertIn("Divisional", d2_json["answer_markdown"])
        self.assertNotIn("20000", d2_json["answer_markdown"])
        # Follow-up question must not falsely auto-strike checklist steps
        self.assertEqual(d2_json["newly_struck_items"], [])

        # Verify history is passed to both Sub-Agent 1 and Sub-Agent 3
        with (
            patch("backend.app.main.analyze_user_input", wraps=analyze_user_input) as spy_intake,
            patch("backend.app.main.synthesize_empathetic_answer", wraps=synthesize_empathetic_answer) as spy_out,
        ):
            client.post(
                "/api/v1/plugin/chat",
                json={"session_id": sid_pass, "message": "Where do I submit it?", "language": "en"},
            )
            self.assertGreaterEqual(len(spy_intake.call_args.kwargs["conversation_history"]), 4)
            self.assertGreaterEqual(len(spy_out.call_args.kwargs["conversation_history"]), 4)

    def test_audio_synthesis_and_voice_turn_and_websocket(self):
        _, client = self._build_test_app_and_client()
        sid = client.post("/api/v1/plugin/sessions").json()["session_id"]

        captured_configs = []

        class FakeLiveSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def send_client_content(self, **kwargs):
                return None

            async def receive(self):
                part = MagicMock()
                part.inline_data = MagicMock(data=b"\x01\x00" * 160)
                model_turn = MagicMock(parts=[part])
                msg1 = MagicMock(server_content=MagicMock(model_turn=model_turn, turn_complete=False))
                msg2 = MagicMock(server_content=MagicMock(model_turn=None, turn_complete=True))
                yield msg1
                yield msg2

        class FakeClient:
            def __init__(self, api_key=None):
                self.aio = MagicMock()
                self.aio.live = MagicMock()

                def _connect(*, model, config=None):
                    captured_configs.append((model, config))
                    return FakeLiveSession()

                self.aio.live.connect = _connect

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "fake-live-key"}),
            patch("google.genai.Client", FakeClient),
        ):
            # 1. Direct synthesis respects grieving emotion hint & wraps PCM16 into WAV
            b64 = synthesize_speech_audio(
                "Please **notify** your Grama Niladhari.",
                language="en",
                emotion="grieving_distressed",
            )
            self.assertIsNotNone(b64)
            wav_bytes = base64.b64decode(b64)
            self.assertTrue(wav_bytes.startswith(b"RIFF"))
            self.assertIn(emotion_voice_style_hint("grieving_distressed"), captured_configs[-1][1].system_instruction)

            # 2. Chat with tts=true populates audio_base64; default chat keeps it None
            chat_no_tts = client.post(
                "/api/v1/plugin/chat",
                json={"session_id": sid, "message": "My father passed away at home", "language": "en"},
            )
            self.assertIsNone(chat_no_tts.json()["audio_base64"])

            chat_tts = client.post(
                "/api/v1/plugin/chat?tts=true",
                json={"session_id": sid, "message": "What is the fee for Form CR2?", "language": "en"},
            )
            self.assertEqual(chat_tts.status_code, 200)
            self.assertIsNotNone(chat_tts.json()["audio_base64"])

            # 3. POST /api/v1/plugin/voice/turn populates chat_response.audio_base64
            with patch(
                "backend.app.main.transcribe_audio_turn",
                return_value=("My father passed away at home", "en"),
            ):
                vt = client.post(
                    "/api/v1/plugin/voice/turn",
                    data={"session_id": sid, "language": "en"},
                    files={"audio": ("voice.webm", b"fake-audio-bytes", "audio/webm")},
                )
            self.assertEqual(vt.status_code, 200)
            vt_json = vt.json()
            self.assertEqual(vt_json["transcript"], "My father passed away at home")
            self.assertIsNotNone(vt_json["chat_response"]["audio_base64"])
            self.assertIn("grieving", vt_json["voice_style_hint"].lower())

            # 4. WS /api/v1/plugin/voice supports binary streaming (start -> bytes -> end) and base64 JSON
            with patch(
                "backend.app.main.transcribe_audio_turn",
                return_value=("We informed the Grama Niladhari", "en"),
            ):
                with client.websocket_connect("/api/v1/plugin/voice") as ws:
                    ws.send_json({"type": "start", "session_id": sid, "language": "en", "mime_type": "audio/webm"})
                    ready_evt = ws.receive_json()
                    self.assertEqual(ready_evt["type"], "ready")

                    ws.send_bytes(b"chunk-1-")
                    ws.send_bytes(b"chunk-2")
                    ws.send_json({"type": "end", "session_id": sid})

                    ev1 = ws.receive_json()
                    ev2 = ws.receive_json()
                    ev3 = ws.receive_json()
                    self.assertEqual(ev1["type"], "transcript")
                    self.assertEqual(ev1["payload"]["transcript"], "We informed the Grama Niladhari")
                    self.assertEqual(ev2["type"], "audio")
                    self.assertTrue(base64.b64decode(ev2["payload"]["audio_base64"]).startswith(b"RIFF"))
                    self.assertEqual(ev3["type"], "response")
                    self.assertIn("home_notify_gn", ev3["payload"]["newly_struck_items"])

                    # Also test single-shot base64 chunk
                    ws.send_json(
                        {
                            "type": "audio_chunk",
                            "session_id": sid,
                            "audio_base64": base64.b64encode(b"audio-chunk").decode("ascii"),
                            "is_final": True,
                        }
                    )
                    self.assertEqual(ws.receive_json()["type"], "transcript")
                    self.assertEqual(ws.receive_json()["type"], "audio")
                    self.assertEqual(ws.receive_json()["type"], "response")

    def test_subagent1_singlish_tanglish_stt_and_subagent3_grounding(self):
        # SinGlish
        si_intake = analyze_user_input("mage thaththa gedara nathi una, grama sevaka lagata yanna onada?")
        self.assertEqual(si_intake.detected_language, "si")
        self.assertEqual(si_intake.detected_emotion, "grieving_distressed")
        self.assertEqual(si_intake.domain_hint, "death_process")
        self.assertIn("Grama Niladhari", si_intake.normalized_queries.canonical_terms)
        self.assertNotIn("Rs.", si_intake.normalized_queries.en)

        # TanGlish
        ta_intake = analyze_user_input("appa veetla iranthutanga, enna form venum?")
        self.assertEqual(ta_intake.detected_language, "ta")
        self.assertEqual(ta_intake.detected_emotion, "grieving_distressed")
        self.assertEqual(ta_intake.domain_hint, "death_process")

        # Voice STT mispronunciations ("bee thirty three", "see r two") without inventing fees
        stt_intake = analyze_user_input("do i need bee thirty three or see r two?")
        self.assertIn("Form B33", stt_intake.normalized_queries.en)
        self.assertIn("Form CR2", stt_intake.normalized_queries.en)
        self.assertNotIn("Rs.", stt_intake.normalized_queries.en)

        # Sub-Agent 3 grieving brevity + URL allowlist enforcement
        sec = RetrievedSection(
            node_id="n1",
            source_id="s1",
            title="RGD Death Registration",
            department="RGD",
            domain="death_process",
            language="en",
            breadcrumb="RGD > Death Registration",
            full_markdown=(
                "Step 1: Notify your Grama Niladhari within 7 days. "
                "Official portal: https://www.rgd.gov.lk/forms and unverified: https://evil.example/phish. "
                + ("Extra detail sentence. " * 25)
            ),
            source_url="https://www.rgd.gov.lk/death",
            effective_from="2024-01-01",
            status="active",
            page_no=1,
            score=0.9,
            matched_snippet="Notify your Grama Niladhari within 7 days.",
        )
        answer_md, citations = synthesize_empathetic_answer(
            user_query="My father passed away",
            target_language="en",
            emotion="grieving_distressed",
            sections=[sec],
            confidence="high",
            url_allowlist=["https://www.rgd.gov.lk"],
        )
        self.assertEqual(len(citations), 1)
        self.assertIn("https://www.rgd.gov.lk/forms", answer_md)
        self.assertNotIn("https://evil.example/phish", answer_md)
        self.assertLess(len(answer_md), 700)

    def test_document_autostrikes_gn_cr2_b18_pii_redaction_and_missing_fields(self):
        _, client = self._build_test_app_and_client()

        # 1. Home session: GN_REPORT -> strikes home_notify_gn; then CR2 -> strikes home_submit_cr2
        sid_home = client.post("/api/v1/plugin/sessions").json()["session_id"]
        gn_resp = client.post(
            "/api/v1/plugin/documents/analyze",
            data={"session_id": sid_home},
            files={"file": ("gn_verification.txt", b"Grama Niladhari residential verification report signed.", "text/plain")},
        )
        self.assertEqual(gn_resp.status_code, 200)
        gn_json = gn_resp.json()
        self.assertEqual(gn_json["detected_doc_type"], "GN_REPORT")
        self.assertEqual(gn_json["checklist_state"]["pathway_id"], "home_natural")
        self.assertIn("home_notify_gn", gn_json["newly_struck_items"])

        cr2_resp = client.post(
            "/api/v1/plugin/documents/analyze",
            data={"session_id": sid_home},
            files={"file": ("declaration.txt", b"Declaration of Death Form CR2", "text/plain")},
        )
        self.assertEqual(cr2_resp.status_code, 200)
        self.assertEqual(cr2_resp.json()["detected_doc_type"], "CR2")
        self.assertIn("home_submit_cr2", cr2_resp.json()["newly_struck_items"])

        # 2. Hospital session: FORM_B33 with missing Medical Officer signature, then CR2 -> strikes hosp_register
        sid_hosp = client.post("/api/v1/plugin/sessions").json()["session_id"]
        b33_resp = client.post(
            "/api/v1/plugin/documents/analyze",
            data={"session_id": sid_hosp},
            files={
                "file": (
                    "b33_incomplete.txt",
                    b"Form B33 Medical Certificate of Cause of Death\nMedical Officer Signature: [missing]\n",
                    "text/plain",
                )
            },
        )
        self.assertEqual(b33_resp.status_code, 200)
        b33_json = b33_resp.json()
        self.assertEqual(b33_json["detected_doc_type"], "FORM_B33")
        self.assertIn("hosp_form_b33", b33_json["newly_struck_items"])
        self.assertIn("Medical Officer signature missing", b33_json["missing_fields"])
        self.assertIn("Medical Officer signature missing", b33_json["assistant_message"])

        cr2_hosp = client.post(
            "/api/v1/plugin/documents/analyze",
            data={"session_id": sid_hosp},
            files={"file": ("hosp_cr2.txt", b"Form CR2 Declaration of Death", "text/plain")},
        )
        self.assertIn("hosp_register", cr2_hosp.json()["newly_struck_items"])

        # 3. Sudden death session: FORM_B18 -> infers sudden_inquest and strikes sudden_form_b18
        sid_sudden = client.post("/api/v1/plugin/sessions").json()["session_id"]
        b18_resp = client.post(
            "/api/v1/plugin/documents/analyze",
            data={"session_id": sid_sudden},
            files={"file": ("inquirer_b18.txt", b"Form B18 Inquirer into Sudden Deaths Certificate", "text/plain")},
        )
        self.assertEqual(b18_resp.status_code, 200)
        b18_json = b18_resp.json()
        self.assertEqual(b18_json["detected_doc_type"], "FORM_B18")
        self.assertEqual(b18_json["checklist_state"]["pathway_id"], "sudden_inquest")
        self.assertIn("sudden_form_b18", b18_json["newly_struck_items"])

        # 4. UNKNOWN doc on fresh session must not lock a pathway
        sid_unk = client.post("/api/v1/plugin/sessions").json()["session_id"]
        unk_resp = client.post(
            "/api/v1/plugin/documents/analyze",
            data={"session_id": sid_unk},
            files={"file": ("random.txt", b"Hello world", "text/plain")},
        )
        self.assertEqual(unk_resp.json()["detected_doc_type"], "UNKNOWN")
        self.assertIsNone(unk_resp.json()["checklist_state"])

        # 5. PII redaction even if Gemini returns raw NIC and phone number in extracted_summary
        fake_resp = MagicMock(
            text='{"detected_doc_type": "FORM_B33", "extracted_summary": "Deceased NIC 196512345678, informant phone 0771234567", "missing_fields": ["Medical Officer signature missing"]}'
        )
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_resp
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}),
            patch("google.genai.Client", return_value=fake_client),
        ):
            doc_type, summary, missing = classify_and_extract_attachment(
                b"dummy bytes", "b33.png", "image/png"
            )
        self.assertEqual(doc_type, "FORM_B33")
        self.assertNotIn("196512345678", summary)
        self.assertNotIn("0771234567", summary)
        self.assertIn("[REDACTED_NIC]", summary)
        self.assertIn("[REDACTED_PHONE]", summary)
        self.assertEqual(missing, ["Medical Officer signature missing"])

    def test_cors_and_admin_url_source_immediately_queryable(self):
        _, client = self._build_test_app_and_client()

        # CORS allows configured Next.js origin and does not allow arbitrary origin
        cors_ok = client.options(
            "/api/v1/plugin/sessions",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
        )
        self.assertEqual(cors_ok.headers.get("access-control-allow-origin"), "http://localhost:3000")

        cors_bad = client.options(
            "/api/v1/plugin/sessions",
            headers={"Origin": "https://untrusted.example.com", "Access-Control-Request-Method": "POST"},
        )
        self.assertIsNone(cors_bad.headers.get("access-control-allow-origin"))

        # Admin login -> Add URL source -> immediate chat query
        login = client.post(
            "/api/v1/admin/login",
            json={"email": "admin@lankacivic.lk", "password": "admin123"},
        )
        self.assertEqual(login.status_code, 200)
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        mock_fetched = FetchedContent(
            markdown_text="# W&OP Pension Benefit\nFor W&OP pension benefit claims, submit Form PD-14 with the certified Death Certificate to your Divisional Secretariat Pension Division.",
            clean_text_hash="hash_pd14_test",
            etag=None,
            last_modified=None,
            branch_used="html_main_content",
        )
        with (
            patch("backend.rag.ingestion_service.fetch_url_content", new=AsyncMock(return_value=mock_fetched)),
            patch("backend.rag.ingestion_service.merge_glossary_file", return_value=0),
        ):
            add_src = client.post(
                "/api/v1/admin/sources",
                headers=headers,
                json={
                    "url": "https://www.pensions.gov.lk/wop",
                    "title": "W&OP Pension Guide",
                    "department": "Department of Pensions",
                    "domain": "pensions",
                    "language": "en",
                    "doc_type": "html",
                },
            )
        self.assertEqual(add_src.status_code, 200)

        sid = client.post("/api/v1/plugin/sessions").json()["session_id"]
        q = client.post(
            "/api/v1/plugin/chat",
            json={"session_id": sid, "message": "Which form is needed for W&OP pension benefit?", "language": "en"},
        )
        self.assertEqual(q.status_code, 200)
        q_json = q.json()
        self.assertIn("PD-14", q_json["answer_markdown"])
        self.assertTrue(any(c["source_url"] == "https://www.pensions.gov.lk/wop" for c in q_json["citations"]))


if __name__ == "__main__":
    unittest.main()
