"""Load the repo-root .env for Backend A CLIs (seeding, eval, smoke check).

Imported FIRST by CLI entrypoints, before backend.rag.db builds its engine from DATABASE_URL.
Library modules never load .env themselves, so the pytest suite stays offline (in-memory Qdrant).
For the FastAPI server use: uvicorn backend.app.main:app --env-file .env
"""

from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)
