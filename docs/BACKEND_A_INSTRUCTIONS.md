# Backend A Developer Instructions — Lanka Civic AI

**Role:** Backend A Engineer (`pipeline/*`, `backend/rag/*`, `eval/*`)  
**Goal:** Connect the working RAG & ingestion scaffold to **Qdrant Cloud**, real **`BAAI/bge-m3`** + cross-encoder reranking, the live Sri Lankan government portals (`REF-01`–`REF-09`), and the **Mon–Fri Fact-Diff Sync**—without modifying Backend B's FastAPI routes (`backend/app/*`) or the Next.js frontend (`frontend/`).

---

## 1. Files You Own

| File | Responsibility |
| :--- | :--- |
| `pipeline/ingest.py` | HTML/PDF downloader (`httpx` + `BeautifulSoup` main-content Markdown extraction) |
| `pipeline/legacy_fonts.py` | 3-branch PDF triage (`born_digital_utf8`, `legacy_font_transcode`, `scanned_ocr` via Document AI) |
| `pipeline/normalizer_text.py` | Unicode NFC + ZWJ stripping + Unicode-category tokenizer + 3–5 char n-gram sparse vectors |
| `pipeline/chunker.py` | Proxy-Pointer structural Markdown chunker + contextual breadcrumb headers |
| `pipeline/glossary_builder.py` | AI auto-extraction of canonical terms & phonetic variants into `data/phonetic_aliases.json` |
| `pipeline/seed_from_csv.py` | CLI seeder crawling all active URLs from `data/sources.csv` |
| `backend/rag/db.py` | SQLAlchemy models (`sources`, `parent_sections`, `fact_changelog`, `chat_sessions`, `chat_messages`, etc.) |
| `backend/rag/indexer.py` | **Qdrant Cloud** (`civic_en` Main, `civic_si`, `civic_ta`) dual dense+sparse upsert & supersession |
| `backend/rag/ingestion_service.py` | Unified `ingest_url_source` / `ingest_pdf_bytes_source` shared by seeding, Admin API & Cron |
| `backend/rag/retriever.py` | **Sub-Agent 2:** Language-routed hybrid search, Convex Combination (`alpha=0.5`), rerank, Proxy-Pointer fetch |
| `backend/rag/sync_scheduler.py` | Weekday-only (`Mon–Fri 02:00 Asia/Colombo`) cron watcher + Gemini Fact-Diff Judge |
| `backend/rag/guardrails.py` | Pre-gen NIC/Phone/Email PII regex gate + dynamic canonical URL allowlist |
| `eval/run_eval.py` | Benchmark script generating `eval/results.json` for the Eval Lab UI |

---

## 2. Local Setup (5 Minutes)

```bash
# From repo root
.venv\Scripts\activate
copy .env.example .env

# Verify offline unit tests pass before editing:
.venv\Scripts\python.exe -m pytest backend/tests -v
```

---

## 3. Your 5 Implementation Tasks (Why & How)

### Task 1: Provision Qdrant Cloud (Free Tier) & Relational DB
- **Why we should do it:**
  - Keeps **zero vector files or BM25 `.pkl` indexes on local laptops**, so all 4 teammates share one live knowledge base.
  - Qdrant Cloud's **Free Tier (1 GB)** costs **0 LKR** and easily holds thousands of chunks across our three language-isolated collections (`civic_en` Main, `civic_si`, `civic_ta`).
  - Isolating collections by language prevents large English statutory documents from skewing Sinhala/Tamil BM25 IDF weights or drowning out native-script passages.
- **How we should do it:**
  1. Create a free cluster at Qdrant Cloud and copy `QDRANT_URL` and `QDRANT_API_KEY` into `.env` (and share them securely with Backend B).
  2. *(Optional for full cloud persistence)* Create a free PostgreSQL database on **Neon** or **Supabase** and set `DATABASE_URL` in `.env` (otherwise SQLite `./lanka_civic.db` works locally).
  3. Run a quick smoke check to auto-create `civic_en`, `civic_si`, and `civic_ta` with named `dense` (`1024d` Cosine) and `sparse` (`IDF`) vectors:
     ```bash
     .venv\Scripts\python.exe -c "from backend.rag.indexer import QdrantCloudIndexer; QdrantCloudIndexer(); print('Collections ready')"
     ```

### Task 2: Enable Real `BAAI/bge-m3` Embeddings & Cross-Encoder Reranking
- **Why we should do it:**
  - The scaffold defaults to `hash-fallback` when `FlagEmbedding` isn't installed so offline tests run in seconds.
  - On real Sri Lankan e-government queries (`arXiv:2608.12820`), **`BAAI/bge-m3` achieves 96.2% (Sinhala→English) and 95.6% (Tamil→English) Recall@15**, compared to <10% for English-only embedders.
  - Adding a cross-encoder reranker (`BAAI/bge-reranker-v2-m3` or Cohere Rerank v4.0 Pro) over the top-50 fused candidates delivers the largest precision boost on mixed prose and fee tables.
- **How we should do it:**
  1. In `requirements.txt`, uncomment `FlagEmbedding>=1.2.11` and install it into `.venv` (`pip install FlagEmbedding`).
  2. Set `EMBEDDING_BACKEND=bge-m3` in `.env`.
  3. *(If your laptop has low RAM/no GPU)*: Keep `FlagEmbedding` for `BGE-M3` (or pre-compute embeddings in Google Colab and push to Qdrant Cloud!) and wire `COHERE_API_KEY` inside `_rerank_candidates()` in `backend/rag/retriever.py` for zero-RAM API reranking.

### Task 3: Crawl, Inspect & Clean the 9 Live Portals (`REF-01`–`REF-09`)
- **Why we should do it:**
  - `data/sources.csv` currently holds the 9 top-level reference URLs (`moha.gov.lk`, `gov.lk`, `icta.lk`, `drp.gov.lk`, `rgd.gov.lk`, `pensions.gov.lk`, `online.ebmd.rgd.gov.lk`, etc.).
  - Real Sri Lankan government sites often put actual forms (`CR2`, `B33`, `B18`, `B63a`) and step-by-step instructions on **sub-pages or linked PDFs**, and some PDFs use legacy non-Unicode fonts (`FM Abhaya`, `Bamini`) or flat scans.
- **How we should do it:**
  1. Run the CSV seeder:
     ```bash
     .venv\Scripts\python.exe -m pipeline.seed_from_csv
     ```
  2. Inspect what was extracted (`sources.chunk_count` and `sources.last_markdown`). If a portal homepage only returned navigation links, work with Person 2 (Data/Docs) to add the direct sub-page and PDF URLs into `data/sources.csv` and re-run `seed_from_csv`.
  3. If any PDF triggers `scanned_ocr` or unreadable legacy glyphs, configure `GOOGLE_CLOUD_PROJECT`, `DOCAI_LOCATION`, and `DOCAI_PROCESSOR_ID` in `.env` so `pipeline/legacy_fonts.py` routes those pages through **Google Cloud Document AI**, and expand `_FM_ABHAYA_SAMPLE_MAP` in `legacy_fonts.py` if needed.

### Task 4: Tune Sub-Agent 2 Retrieval & Verify Mon–Fri Fact-Diff Sync
- **Why we should do it:**
  - `HybridRetrieverAgent.retrieve()` (`backend/rag/retriever.py`) fuses dense (`BGE-M3`) + sparse (`Char-N-Gram BM25`) via Convex Combination (`alpha=0.5`). Tuning `alpha` and `top_k` on real crawled pages ensures exact form codes (`B33`, `CR2`) and Sinhala/Tamil queries both rank at the top.
  - Verifying `sync_scheduler.py` ensures the **Monday–Friday (`0 2 * * 1-5 Asia/Colombo`)** watcher ignores noisy HTML banner changes and captures real fee/deadline changes into `fact_changelog` while marking old chunks `status="superseded"`.
- **How we should do it:**
  1. Run retrieval smoke tests against your live Qdrant Cloud cluster for English, Sinhala, Tamil, and SinGlish queries.
  2. Test `run_incremental_sync` (with `GEMINI_API_KEY` set in `.env`) to confirm `judge_fact_change()` distinguishes layout edits from real rule/fee updates.

### Task 5: Run & Publish the Golden Evaluation Benchmark (`eval/run_eval.py`)
- **Why we should do it:**
  - `GET /api/v1/plugin/eval/metrics` reads `eval/results.json` directly to power the frontend's **Eval Lab** tab for judges. Running it on the real `BGE-M3` + Qdrant Cloud stack gives you verified, defensible numbers instead of placeholder scores.
- **How we should do it:**
  1. Work with Person 2 (Docs/QA Lead) to expand `data/eval/golden_eval_qa.json` to 30–40 trilingual queries (including SinGlish/TanGlish and out-of-scope traps).
  2. Point `eval/run_eval.py` at your seeded Qdrant Cloud cluster (or keep the seeded fixture + real corpus), run:
     ```bash
     .venv\Scripts\python.exe -m eval.run_eval
     ```
  3. Commit the generated `eval/results.json`.

---

## 4. Verification Checklist Before Merging

Always run the automated test suite after your changes:
```bash
.venv\Scripts\python.exe -m pytest backend/tests -v
```
*(Tests automatically default to in-memory Qdrant + `hash-fallback` so they stay fast and safe in CI.)*
