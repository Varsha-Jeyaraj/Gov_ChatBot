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
- **Data-Driven Interactive Workflows (`data/workflows/*.json`):** `death_process.json` powers triage (`home_natural`, `hospital`, `sudden_inquest`) and auto-strikes To-Do items via chat, voice, or uploaded attachments (`Form B33`, `GN Report`, `CR2`, `Form B18`).
- **Weekday-Only Fact-Diff Dynamic Sync (`Mon–Fri 02:00 Asia/Colombo`):** `backend/rag/sync_scheduler.py` skips weekends and uses Clean-Markdown hashing + Gemini Fact-Diff Judge to capture rule/fee changes and mark prior versions `superseded`.
- **JWT-Protected Admin Portal API (`/api/v1/admin/*`):** Add new government URLs or upload PDFs/DOCX for any domain and query them immediately.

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
python -m unittest discover -s backend/tests -v
python eval/run_eval.py
```
