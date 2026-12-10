"""Citizen accounts: register / login / me, and conversations that follow the account."""

import os
from pathlib import Path
import tempfile
import unittest

os.environ["EMBEDDING_BACKEND"] = "hash-fallback"
os.environ["DISABLE_SCHEDULER"] = "true"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-bytes-long"

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.main import create_app
from backend.rag.db import build_engine, get_db, init_db
from backend.rag.indexer import QdrantCloudIndexer


class TestCitizenAuth(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.engine = build_engine(f"sqlite:///{Path(self.tmp_dir.name) / 'citizen.db'}")
        init_db(self.engine)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine, future=True)
        app = create_app(indexer=QdrantCloudIndexer(), enable_scheduler=False)

        def override_db():
            db = SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_db
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _register(self, email="nimali@example.lk", password="s3cretpass", anon=None):
        return self.client.post(
            "/api/v1/auth/register",
            json={"name": "Nimali Perera", "email": email, "password": password, "anonymous_user_id": anon},
        )

    def test_register_login_me(self):
        res = self._register(email="Nimali@Example.lk")
        self.assertEqual(res.status_code, 201, res.text)
        body = res.json()
        self.assertEqual(body["user"]["email"], "nimali@example.lk")
        self.assertTrue(body["access_token"])

        dup = self._register(email="nimali@example.lk")
        self.assertEqual(dup.status_code, 409)

        bad = self.client.post("/api/v1/auth/login", json={"email": "nimali@example.lk", "password": "wrong-pass"})
        self.assertEqual(bad.status_code, 401)

        ok = self.client.post("/api/v1/auth/login", json={"email": "NIMALI@example.lk", "password": "s3cretpass"})
        self.assertEqual(ok.status_code, 200, ok.text)
        token = ok.json()["access_token"]

        me = self.client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["name"], "Nimali Perera")

        self.assertEqual(self.client.get("/api/v1/auth/me").status_code, 401)
        expired = self.client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
        self.assertEqual(expired.status_code, 401)

    def test_short_password_rejected(self):
        self.assertEqual(self._register(password="short").status_code, 422)

    def test_sessions_follow_account_and_anon_history_is_claimed(self):
        anon = "anon_test-browser"
        sid_anon = self.client.post("/api/v1/plugin/sessions", json={"user_id": anon}).json()["session_id"]

        token = self._register(anon=anon).json()["access_token"]
        auth = {"Authorization": f"Bearer {token}"}

        sid_acct = self.client.post("/api/v1/plugin/sessions", json={"user_id": anon}, headers=auth).json()[
            "session_id"
        ]

        listed = self.client.get(f"/api/v1/plugin/sessions?user_id={anon}", headers=auth).json()
        self.assertEqual({s["session_id"] for s in listed}, {sid_anon, sid_acct})

        # The anonymous browser id no longer owns them, and account history is private.
        self.assertEqual(self.client.get(f"/api/v1/plugin/sessions?user_id={anon}").json(), [])
        self.assertEqual(self.client.get(f"/api/v1/plugin/sessions/{sid_acct}").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/v1/plugin/sessions/{sid_acct}").status_code, 404)

        other = self._register(email="other@example.lk").json()["access_token"]
        other_auth = {"Authorization": f"Bearer {other}"}
        self.assertEqual(self.client.get(f"/api/v1/plugin/sessions/{sid_acct}", headers=other_auth).status_code, 404)

        self.assertEqual(self.client.get(f"/api/v1/plugin/sessions/{sid_acct}", headers=auth).status_code, 200)
        self.assertEqual(self.client.delete(f"/api/v1/plugin/sessions/{sid_acct}", headers=auth).status_code, 200)


if __name__ == "__main__":
    unittest.main()
