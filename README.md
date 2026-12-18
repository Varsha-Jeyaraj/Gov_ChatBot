# Lanka Civic AI — Superapp RAG Chatbot Plugin

A trilingual (**English, Sinhala, Tamil**, plus **SinGlish/TanGlish**) Sri Lankan government services chatbot, built as a FastAPI plugin for Superapp integration. It answers only from indexed official sources, cites allowlisted government URLs, and walks citizens through a step-by-step checklist for each service.

Service domains shipped as data packs: **death registration & post-death process** (the flagship), **birth registration** and **marriage registration**. More can be added without code changes (see below).

## Core Architecture
- **Language-isolated Qdrant Cloud collections:**
  - `civic_en` — main English store
  - `civic_si` — Sinhala store (NFC + zero-width-stripped)
  - `civic_ta` — Tamil store (NFC)

  Each point holds a dense vector (default `gemini-embedding-2` at 1024 dims, set by `EMBEDDING_BACKEND`; local BGE-M3 is optional) and a 3–5 character n-gram sparse vector for BM25-style matching. English queries search `civic_en`; Sinhala and Tamil queries search their own store **and** `civic_en`.
- **3-sub-agent pipeline:**
  1. [backend/app/agents/intake_agent.py](backend/app/agents/intake_agent.py): PII gate (Sri Lankan NIC, mobile numbers and email, in [backend/rag/guardrails.py](backend/rag/guardrails.py)), phonetic/SinGlish/TanGlish and speech-to-text normalization, query expansion into all three languages, follow-up context from chat history, and emotion detection.
  2. [backend/rag/retriever.py](backend/rag/retriever.py): hybrid search (dense + char-n-gram sparse, fused by convex combination with `alpha=0.5`), reranking (`RERANKER_BACKEND`: Gemini by default; `bge`, `cohere` or `none`), then a Proxy-Pointer lookup that returns the full parent section from the relational DB. Passages scoring below `RERANK_MIN_SCORE` are dropped. If nothing is left, the result is `insufficient_evidence` and the bot declines instead of guessing.
  3. [backend/app/agents/output_agent.py](backend/app/agents/output_agent.py): emotion-aware answer synthesis grounded in the retrieved sections, with every URL checked against the source allowlist.
- **Data-driven service domains** (`data/workflows/*.json` plus admin-uploaded packs, loaded by [backend/app/domain_registry.py](backend/app/domain_registry.py)): each pack drives routing, triage, the To-Do checklist and document checks for one service. For example, `death_process.json` triages into `home_natural`, `hospital` or `sudden_inquest` and strikes checklist items from chat, voice or uploaded documents (`Form B33`, `GN Report`, `CR2`, `Form B18`). The pack's steps are the fixed base; when an answer covers something they don't (e.g. the pension of the deceased), its steps are inserted into the same list ([backend/app/answer_checklist.py](backend/app/answer_checklist.py)). Checklists are shown in the user's language ([backend/app/checklist_i18n.py](backend/app/checklist_i18n.py)).
- **Voice:** Gemini Live over a WebSocket, plus push-to-talk transcription and text-to-speech. Gemini-TTS through Cloud Text-to-Speech is the fallback ([backend/app/voice_live.py](backend/app/voice_live.py)).
- **Weekday fact-diff sync (Mon–Fri 02:00 Asia/Colombo):** [backend/rag/sync_scheduler.py](backend/rag/sync_scheduler.py) re-fetches watched sources, compares clean-Markdown hashes, asks a Gemini fact-diff judge whether rules or fees changed, re-indexes the source if so, and marks the old version `superseded`. Locally this runs in-process (APScheduler). On Cloud Run it runs as a job (`python -m pipeline.run_sync`), because the API scales to zero there.
- **JWT-protected admin API (`/api/v1/admin/*`):** add government URLs or upload documents (PDF, or plain text/Markdown) for any domain, manage domain packs, and trigger or inspect the sync.

## API Overview

| Area | Endpoints |
|---|---|
| Health | `GET /health` |
| Chat sessions | `POST/GET /api/v1/plugin/sessions`, `GET/DELETE /api/v1/plugin/sessions/{id}` |
| Chat | `POST /api/v1/plugin/chat` |
| Checklist | `PATCH /api/v1/plugin/checklist/{session_id}/toggle` |
| Document check | `POST /api/v1/plugin/documents/analyze` |
| Voice | `POST /api/v1/plugin/voice/transcribe`, `POST /api/v1/plugin/speech`, `POST /api/v1/plugin/voice/turn`, `WS /api/v1/plugin/voice` |
| Eval | `GET /api/v1/plugin/eval/metrics` |
| Admin auth | `POST /api/v1/admin/login` |
| Admin sources | `GET/POST /api/v1/admin/sources`, `DELETE /api/v1/admin/sources/{id}`, `POST /api/v1/admin/documents` |
| Admin sync | `GET /api/v1/admin/sync/status`, `POST /api/v1/admin/sync/trigger`, `GET /api/v1/admin/sync/changelog` |
| Admin domains | `GET /api/v1/admin/domains`, `GET /api/v1/admin/workflows`, `GET/PUT/DELETE /api/v1/admin/workflows/{id}` |

The live OpenAPI docs are served at `/docs` when the server is running.

## Adding a New Service Domain (data only, no code changes)

All sub-agents read domain knowledge from [backend/app/domain_registry.py](backend/app/domain_registry.py), which is built from data:

1. **Knowledge (required):** add sources tagged with a `domain` id (e.g. `birth_process`), either as rows in `data/sources.csv` (then run the seeder or the sync) or through `POST /api/v1/admin/sources` / `POST /api/v1/admin/documents`. The chatbot answers from them immediately. The words in the domain id (e.g. `tourist_visa` → "tourist", "visa") are enough for basic routing.
2. **Domain pack (optional, recommended):** adds multilingual routing keywords, a triage question, a step-by-step checklist and document checks. Either add `data/workflows/<id>.json` (codebase) or call `PUT /api/v1/admin/workflows/<id>` (admin UI; stored in the DB and overrides a file pack with the same id). Use `death_process.json` as the template. Key fields:
   - `domain`, `description`, `starter_prompt`, `trigger_keywords` (EN/SI/TA/SinGlish/TanGlish), `context_keywords`
   - `triage_question`, `quick_replies`, `pathways` (`detect_keywords`, `steps` with `strike_keywords` / `strike_doc_types`), `default_pathway`
   - `documents`: `doc_type`, `label`, `cues`, `infer_pathway`, `missing_field_rules` (`pattern` regex + `label`)
3. **Checklist translations (optional):** after editing a file pack's steps, run `python -m backend.scripts.translate_checklists` to store Sinhala and Tamil versions in the pack.
4. **Pronunciation variants (optional):** add canonical terms to `data/phonetic_aliases.json`.

`GET /api/v1/admin/domains` lists every domain the chatbot knows, with source counts and whether it has a checklist. Packs are validated on upload (HTTP 422 with the reason if a pack is invalid).

In `data/sources.csv`, `status=active` rows are fetched, chunked, embedded and watched by the sync. `status=reference` rows are only registered for the citation allowlist.

## Quickstart (Backend)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Fill in QDRANT_URL, QDRANT_API_KEY, DATABASE_URL, GEMINI_API_KEY and the Vertex settings
# (GEMINI_BACKEND, GOOGLE_CLOUD_PROJECT, GOOGLE_APPLICATION_CREDENTIALS or VERTEX_API_KEY).
python -m pipeline.smoke_check            # read-only check of Gemini, embeddings, Qdrant and the DB
python -m pipeline.seed_from_csv          # index data/sources.csv (unchanged pages are skipped)
uvicorn backend.app.main:app --reload --port 8000
```
The app loads `.env` on startup. `DATABASE_URL` defaults to a local SQLite file. Use Postgres (e.g. Neon) for a shared database, and `python -m pipeline.migrate_sqlite_to_db` to copy a locally seeded SQLite database into it. Everyone on the team must use the same `EMBEDDING_BACKEND`, because the indexer refuses to mix embedding models in one collection.

Other pipeline tools:
- `python -m pipeline.run_sync [--dry-run] [--force-weekday]` runs the fact-diff sync once.
- `python -m pipeline.discover_links` crawls portal homepages for candidate sub-pages and PDFs and writes `data/discovered_links.csv` for review.
- `python -m pipeline.smoke_check --recreate-collections` **drops and recreates** the `civic_*` collections. This is destructive.

## Run Tests & Benchmark
```bash
python -m pytest backend/tests -v    # offline: in-memory Qdrant, SQLite, no API calls
python eval/run_eval.py              # live eval (needs .env), read-only
```
Use `pytest`, not `unittest`. [backend/tests/conftest.py](backend/tests/conftest.py) blanks the credentials from `.env` so the tests never touch the shared Qdrant, database or Vertex, and only pytest loads that file.

`eval/run_eval.py` runs the golden set in `data/eval/golden_eval_qa.json` (English, Sinhala, Tamil, SinGlish/TanGlish, out-of-scope and PII questions) against the **live** Qdrant collections and database. It only reads. It measures a dense-only baseline, hybrid search without the reranker, and the full pipeline, then scores the full pipeline's answers with fact checks and a Gemini judge. Results go to `eval/results.json` and `eval/report.md`. Use `--no-answers` for retrieval only, `--only en01,sg02` for a subset, and `--check-links` to HTTP-check the cited URLs.

## Deployment (Google Cloud Run)
The [Dockerfile](Dockerfile) builds one image for both the API service and the weekday sync job (`python -m pipeline.run_sync`, started Mon–Fri 02:00 Asia/Colombo by Cloud Scheduler). The image sets `DISABLE_SCHEDULER=true`. Non-secret settings are in [deploy/cloudrun.env.yaml](deploy/cloudrun.env.yaml), for use with `--env-vars-file`. Secrets (`QDRANT_URL`, `QDRANT_API_KEY`, `DATABASE_URL`, `JWT_SECRET_KEY`, `ADMIN_PASSWORD`) come from Secret Manager, and Vertex AI auth comes from the service account attached to the service. Set `CORS_ALLOW_ORIGINS` to the Superapp's origins.
