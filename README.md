# Lanka Civic AI — Superapp RAG Chatbot Plugin

General-purpose, trilingual (**English, Sinhala, Tamil + SinGlish/TanGlish**) Sri Lankan Government AI Chatbot plugin built for Superapp integration, starting with **Phase 1: Death Registration & Post-Death Process**.

## Core Architecture
- **Language-Isolated Qdrant Cloud Collections (0 LKR Free Tier):**
  - `civic_en` (**Main** English store)
  - `civic_si` (**Sinhala** store — NFC + ZWJ-stripped 3–5 char-n-gram BM25 + BGE-M3 dense)
  - `civic_ta` (**Tamil** store — NFC 3–5 char-n-gram BM25 + BGE-M3 dense)
- **3-Sub-Agent Pipeline:**
  1. `backend/app/agents/intake_agent.py` — PII regex gate (NIC/Phone/Email), AI-automated phonetic/SinGlish/TanGlish normalizer, 3-language query expansion, and emotion detection.
  2. `backend/rag/retriever.py` — Language-routed hybrid search (BGE-M3 + Char-N-Gram BM25 + Convex Combination `alpha=0.5` + Cross-Encoder Rerank + Proxy-Pointer full parent section fetch + CRAG check).
  3. `backend/app/agents/output_agent.py` — Emotion-aware empathetic synthesizer + canonical URL allowlist verification.
- **Data-Driven Service Domains (`data/workflows/*.json` + admin-uploaded packs):** each pack drives routing, triage, checklists and document checks for one service; `death_process.json` powers triage (`home_natural`, `hospital`, `sudden_inquest`) and auto-strikes To-Do items via chat, voice, or uploaded attachments (`Form B33`, `GN Report`, `CR2`, `Form B18`).
- **Weekday-Only Fact-Diff Dynamic Sync (`Mon–Fri 02:00 Asia/Colombo`):** `backend/rag/sync_scheduler.py` skips weekends and uses Clean-Markdown hashing + Gemini Fact-Diff Judge to capture rule/fee changes and mark prior versions `superseded`.
- **JWT-Protected Admin Portal API (`/api/v1/admin/*`):** Add new government URLs or upload PDFs/DOCX for any domain and query them immediately.

## Adding a New Service Domain (data only, no code changes)

All sub-agents read domain knowledge from `backend/app/domain_registry.py`, which is built from data:

1. **Knowledge (required):** add sources tagged with a `domain` id (e.g. `birth_process`), either as rows in `data/sources.csv` (then run the sync) or through `POST /api/v1/admin/sources` / `POST /api/v1/admin/documents`. The chatbot answers from them immediately; the domain id's words (e.g. `tourist_visa` → "tourist", "visa") are enough for basic routing.
2. **Domain pack (optional, recommended):** gives multilingual routing keywords, a triage question, a step-by-step checklist, and document checks. Either add `data/workflows/<id>.json` (codebase) or `PUT /api/v1/admin/workflows/<id>` (admin UI, stored in the DB and overriding a file pack with the same id). Use `death_process.json` as the template. Key fields:
   - `domain`, `description`, `starter_prompt`, `trigger_keywords` (EN/SI/TA/SinGlish/TanGlish), `context_keywords`
   - `triage_question`, `quick_replies`, `pathways` (`detect_keywords`, `steps` with `strike_keywords` / `strike_doc_types`), `default_pathway`
   - `documents`: `doc_type`, `label`, `cues`, `infer_pathway`, `missing_field_rules` (`pattern` regex + `label`)
3. **Pronunciation variants (optional):** add canonical terms to `data/phonetic_aliases.json`.

`GET /api/v1/admin/domains` lists every domain the chatbot knows, with source counts and whether it has a checklist. Packs are validated on upload (HTTP 422 with the reason if invalid).

## Quickstart (Backend)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Add QDRANT_URL, QDRANT_API_KEY, GEMINI_API_KEY in .env
uvicorn backend.app.main:app --reload --port 8000
```

## Run Tests & Benchmark
```bash
python -m unittest discover -s backend/tests -v   # offline, in-memory
python eval/run_eval.py                            # live eval (needs .env), read-only
```
`eval/run_eval.py` runs the golden set in `data/eval/golden_eval_qa.json` (English, Sinhala, Tamil,
SinGlish/TanGlish, out-of-scope and PII questions) against the **live** Qdrant collections and database.
It only reads. It measures a dense-only baseline, hybrid search without the reranker, and the full
pipeline, then scores the full pipeline's answers with fact checks and a Gemini judge. Results go to
`eval/results.json` and `eval/report.md`. Use `--no-answers` for retrieval only, `--only en01,sg02` for
a subset, and `--check-links` to HTTP-check the cited URLs.
