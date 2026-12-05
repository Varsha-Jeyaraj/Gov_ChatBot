# Lanka Civic AI — 4-Person Team Setup Guide

## Team Roles
1. **Frontend Engineer (Next.js App Router):** Build inside `frontend/` following your standalone Frontend Design Doc (`NEXT_PUBLIC_USE_MOCK=true` until Backend B is running on `http://localhost:8000`).
2. **Documentation, Data Curation & QA Lead:** Populate real official URLs in `data/sources.csv`, verify `data/workflows/death_process.json`, expand `data/eval/golden_eval_qa.json`, and maintain `docs/` (`ARCHITECTURE.md`, `RESPONSIBLE_AI.md`, `SUPERAPP_INTEGRATION_GUIDE.md`, `ADMIN_GUIDE.md`, `DEMO_SCRIPT_AND_PITCH.md`).
3. **Backend A (Ingestion, Qdrant Cloud & Search Agent):** Owns `pipeline/` and `backend/rag/`. Configure `.env` with `QDRANT_URL` + `QDRANT_API_KEY` (Qdrant Cloud Free Tier) and `DATABASE_URL` (Neon/Supabase Free Postgres or SQLite).
4. **Backend B (FastAPI Gateway, Admin Auth, Sub-Agents 1 & 3, Voice & Docs):** Owns `backend/app/`.

## Running the Backend Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn backend.app.main:app --reload --port 8000
```

## Running Tests
```bash
python -m unittest discover -s backend/tests -v
```
