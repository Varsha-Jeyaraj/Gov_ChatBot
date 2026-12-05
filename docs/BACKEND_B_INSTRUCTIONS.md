# Backend B Developer Instructions — Lanka Civic AI

**Role:** Backend B Engineer (`backend/app/*`)  
**Goal:** Turn the working FastAPI scaffold into a live, voice-enabled, multi-turn, multimodal Superapp Plugin & Admin Gateway—without modifying Backend A's RAG/ingestion code (`backend/rag/*`, `pipeline/*`) or the Next.js frontend (`frontend/`).

---

## 1. Files You Own

| File | Responsibility |
| :--- | :--- |
| `backend/app/main.py` | FastAPI app, plugin endpoints (`/api/v1/plugin/*`), WebSocket `/voice`, CORS & lifespan |
| `backend/app/schemas.py` | Locked Pydantic contracts (must stay synchronized with `frontend/src/types/api.ts`) |
| `backend/app/auth.py` | JWT Admin login & `require_admin` dependency |
| `backend/app/admin_routes.py` | `/api/v1/admin/*` routes (Add URLs, Upload Docs, Sync status/trigger, Changelog) |
| `backend/app/agents/intake_agent.py` | **Sub-Agent 1:** PII gate, phonetic/SinGlish/TanGlish normalization, 3-lang expansion, emotion tag |
| `backend/app/agents/output_agent.py` | **Sub-Agent 3:** Emotion-aware empathetic synthesis, citation grounding, URL allowlist |
| `backend/app/checklist_engine.py` | Generic data-driven workflow & auto-strike To-Do engine (`data/workflows/*.json`) |
| `backend/app/doc_analyzer.py` | Multimodal attachment classifier & extractor (`Form B33`, `GN_REPORT`, `CR2`, `B18`, `NIC`) |
| `backend/app/voice_live.py` | Voice transcription, Gemini Live API audio bridge, and emotion-paced audio output |

---

## 2. Local Setup (5 Minutes)

```bash
# From repo root
.venv\Scripts\activate
copy .env.example .env
# Fill in GEMINI_API_KEY, JWT_SECRET_KEY, ADMIN_EMAIL, ADMIN_PASSWORD
# (Get QDRANT_URL and QDRANT_API_KEY from Backend A when ready; tests run offline without them)

# Verify existing tests pass before you start editing:
.venv\Scripts\python.exe -m pytest backend/tests -v

# Start the API server:
.venv\Scripts\uvicorn.exe backend.app.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` to test endpoints via Swagger UI.

---

## 3. Your 5 Implementation Tasks

### Task 1: Pass Multi-Turn Conversation Memory into Sub-Agents (`main.py` + `agents/`)
`ChatSessionModel` and `ChatMessageModel` (plus `GET /api/v1/plugin/sessions`, `GET /api/v1/plugin/sessions/{session_id}`, and `DELETE /api/v1/plugin/sessions/{session_id}`) are already implemented in `backend/rag/db.py` and `backend/app/main.py` so users can switch between multiple saved chats.
- **What remains for you:** Load the last 6–10 `ChatMessageModel` turns for `req.session_id` inside `_run_chat_pipeline` and pass that history into `analyze_user_input(...)` (Sub-Agent 1) and `synthesize_empathetic_answer(...)` (Sub-Agent 3) so follow-up questions like *"What is the fee for that?"* or *"Which office do I take it to?"* resolve cleanly.

### Task 2: Implement Real Spoken Audio Output (`voice_live.py` & `main.py`)
Currently:
- `POST /api/v1/plugin/voice/turn` transcribes audio and returns `voice_style_hint` as text, while `ChatResponse.audio_base64` is `None`.
- `WS /api/v1/plugin/voice` expects JSON `{"session_id": ..., "transcript": ...}` rather than live audio frames.

**What to implement:**
1. Add a TTS / Gemini Live synthesis function in `backend/app/voice_live.py` (using **Gemini Live API** `gemini-2.5-flash-native-audio-preview` / `gemini-3.8-live` or **Google Cloud TTS** for `en-US`, `si-LK`, `ta-IN`) that respects `emotion_voice_style_hint(emotion)` (slower, gentle pace when `grieving_distressed`).
2. Populate `audio_base64` in `ChatResponse` for `/api/v1/plugin/voice/turn` (and optionally when a `tts=true` flag is requested).
3. Upgrade `WS /api/v1/plugin/voice` to accept binary/base64 audio chunks, transcribe/stream via Gemini Live, run `_run_chat_pipeline`, and stream back `{ "type": "transcript" | "audio" | "response", "payload": ... }` matching `frontend_design_doc.md`.

### Task 3: Tune Sub-Agent 1 & Sub-Agent 3 Prompts with Live Gemini (`intake_agent.py`, `output_agent.py`)
- Test `analyze_user_input` with real `GEMINI_API_KEY` on:
  - SinGlish: `"mage thaththa gedara nathi una, grama sevaka lagata yanna onada?"`
  - TanGlish: `"appa veetla iranthutanga, enna form venum?"`
  - Voice STT mispronunciations: `"bee thirty three"`, `"see r two"`.
- Verify Sub-Agent 1 **never** invents fees/form numbers during query expansion (no HyDE).
- Verify Sub-Agent 3 keeps answers brief and gentle (1–2 immediate steps first) when `detected_emotion == "grieving_distressed"`, while always including grounded `citations[]` and passing `validate_output_urls(...)`.

### Task 4: Harden Document Attachment Auto-Strike (`doc_analyzer.py` + `checklist_engine.py`)
- Test `POST /api/v1/plugin/documents/analyze` with real sample images/PDFs of:
  - Hospital **Form B33** (should auto-infer `hospital` pathway if not set and strike `hosp_form_b33`).
  - **Grama Niladhari Report** (`GN_REPORT` → strikes `home_notify_gn`).
  - **Form CR2** (`CR2` → strikes `home_submit_cr2` / `hosp_register`).
  - **Form B18** (`FORM_B18` → infers `sudden_inquest` and strikes `sudden_form_b18`).
- Ensure `extracted_summary` **never** echoes raw Sri Lankan NIC numbers or phone numbers.
- Surface helpful `missing_fields` (e.g., `"Medical Officer signature missing"`) when a form is incomplete.

### Task 5: Frontend Integration & Security Hardening
- Coordinate with the Next.js Frontend teammate (`NEXT_PUBLIC_USE_MOCK=false`, `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000`):
  - Test `POST /api/v1/plugin/sessions`
  - Test `POST /api/v1/plugin/chat`
  - Test `POST /api/v1/plugin/documents/analyze`
  - Test `POST /api/v1/plugin/voice/turn`
  - Test `POST /api/v1/admin/login` → `POST /api/v1/admin/sources` → immediate chat query on the newly added URL!
- Before demo/deployment: set strong `JWT_SECRET_KEY` and `ADMIN_PASSWORD` in `.env` and restrict `CORSMiddleware` `allow_origins` to your deployed Next.js origin.

---

## 4. Verification Checklist Before Merging

Always run the test suite after your changes:
```bash
.venv\Scripts\python.exe -m pytest backend/tests -v
```
Add new unit tests in `backend/tests/` for:
- Multi-turn follow-up context retention per `session_id`
- Audio synthesis / `audio_base64` generation (mocking external Gemini/TTS client in unit tests)
- `GN_REPORT`, `CR2`, and `FORM_B18` attachment auto-strikes
