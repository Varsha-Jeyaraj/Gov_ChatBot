"""Keep the test suite fully offline, whatever is in the developer's .env.

backend.app.main.create_app() calls load_dotenv(override=False). Because that never overrides
variables that already exist, pinning them here (before any test module imports the app) stops
real credentials from leaking into tests - which otherwise wrote hash-fallback fixtures into the
shared Qdrant Cloud collections, spent Vertex credits, and broke admin-login tests.
"""

import os

_OFFLINE_ENV = {
    # Vector store: empty URL -> in-memory Qdrant
    "QDRANT_URL": "",
    "QDRANT_API_KEY": "",
    # Relational store: never touch the shared Postgres
    "DATABASE_URL": "sqlite:///./lanka_civic_test.db",
    # Gemini / Vertex: no credentials -> deterministic fallbacks
    "GEMINI_BACKEND": "studio",
    "GEMINI_API_KEY": "",
    "VERTEX_API_KEY": "",
    "GOOGLE_CLOUD_PROJECT": "",
    "GOOGLE_APPLICATION_CREDENTIALS": "",
    "DOCAI_PROCESSOR_ID": "",
    "COHERE_API_KEY": "",
    "EMBEDDING_BACKEND": "hash-fallback",
    "RERANKER_BACKEND": "none",
    # App defaults the tests log in with
    "ADMIN_EMAIL": "admin@lankacivic.lk",
    "ADMIN_PASSWORD": "admin123",
    "DISABLE_SCHEDULER": "true",
}

for _key, _value in _OFFLINE_ENV.items():
    os.environ[_key] = _value
