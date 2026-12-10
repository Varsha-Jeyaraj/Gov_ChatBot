"""Transcribe-only voice endpoint, on-demand speech endpoint, and audio MIME detection."""

import base64
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

os.environ["EMBEDDING_BACKEND"] = "hash-fallback"
os.environ["DISABLE_SCHEDULER"] = "true"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-bytes-long"

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.main import create_app
from backend.app.voice_live import accent_instruction, audio_mime_type, voice_for_language
from backend.rag.db import ChatMessageModel, build_engine, get_db, init_db
from backend.rag.indexer import QdrantCloudIndexer


class TestVoiceEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.engine = build_engine(f"sqlite:///{Path(self.tmp_dir.name) / 'voice.db'}")
        init_db(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine, future=True)
        app = create_app(indexer=QdrantCloudIndexer(), enable_scheduler=False)

        def override_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_db
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def test_transcribe_returns_transcript_without_answering_or_saving(self):
        with patch(
            "backend.app.main.transcribe_audio_turn",
            return_value=("thaththa nathi una", "si"),
        ) as fake_stt:
            res = self.client.post(
                "/api/v1/plugin/voice/transcribe",
                data={"language": "si"},
                files={"audio": ("voice.webm", b"fake-audio", "audio/webm")},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"transcript": "thaththa nathi una", "language": "si"})
        self.assertEqual(fake_stt.call_args.args, (b"fake-audio", "audio/webm", "si"))
        db = self.SessionLocal()
        try:
            self.assertEqual(db.query(ChatMessageModel).count(), 0)
        finally:
            db.close()

    def test_transcribe_rejects_empty_audio(self):
        res = self.client.post(
            "/api/v1/plugin/voice/transcribe",
            data={"language": "en"},
            files={"audio": ("voice.webm", b"", "audio/webm")},
        )
        self.assertEqual(res.status_code, 422)

    def test_speech_returns_audio_with_mime_type(self):
        wav_b64 = base64.b64encode(b"RIFF....WAVEfmt ").decode()
        fake_tts = AsyncMock(return_value=wav_b64)
        with patch("backend.app.main.synthesize_speech_audio_async", fake_tts):
            res = self.client.post(
                "/api/v1/plugin/speech",
                json={"text": "இறப்பைப் பதிவு செய்ய", "language": "ta", "emotion": "grieving_distressed"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"audio_base64": wav_b64, "mime_type": "audio/wav"})
        fake_tts.assert_awaited_once_with("இறப்பைப் பதிவு செய்ய", language="ta", emotion="grieving_distressed")

    def test_speech_without_audio_returns_nulls(self):
        with patch("backend.app.main.synthesize_speech_audio_async", AsyncMock(return_value=None)):
            res = self.client.post("/api/v1/plugin/speech", json={"text": "Hello", "language": "en"})
        self.assertEqual(res.json(), {"audio_base64": None, "mime_type": None})

    def test_audio_mime_type_detects_wav_and_mp3(self):
        self.assertEqual(audio_mime_type(base64.b64encode(b"RIFFxxxxWAVE").decode()), "audio/wav")
        self.assertEqual(audio_mime_type(base64.b64encode(b"ID3\x04rest").decode()), "audio/mpeg")
        self.assertIsNone(audio_mime_type(None))

    def test_tamil_gets_written_form_instruction_and_charon_voice(self):
        self.assertIn("thēvai", accent_instruction("ta"))
        self.assertNotIn("thēvai", accent_instruction("en"))
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_VOICE_TA", None)
            self.assertEqual(voice_for_language("ta"), "Charon")


if __name__ == "__main__":
    unittest.main()
