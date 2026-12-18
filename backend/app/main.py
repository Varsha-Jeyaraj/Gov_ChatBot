"""FastAPI entry point for Lanka Civic AI Superapp Plugin & Admin Gateway."""

import asyncio
import base64
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta
import json
import os
from typing import Dict, List, Optional
import uuid

from dotenv import load_dotenv
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.app import admin_routes, citizen_routes
from backend.app.auth import citizen_owner_id, optional_citizen
from backend.app.agents.intake_agent import analyze_user_input
from backend.app.agents.output_agent import synthesize_empathetic_answer
from backend.app.checklist_engine import ChecklistEngine
from backend.app.checklist_i18n import struck_notice
from backend.app.doc_analyzer import classify_and_extract_attachment
from backend.app.domain_registry import get_domain_registry
from backend.app.schemas import (
    ChatHistoryMessage,
    ChatRequest,
    ChatResponse,
    ChatSessionDetailResponse,
    ChatSessionSummary,
    ChecklistState,
    ChecklistToggleRequest,
    Citation,
    DocumentAnalyzeResponse,
    EvalMetricsBucket,
    EvalMetricsResponse,
    SessionCreateRequest,
    SessionCreateResponse,
    SpeechRequest,
    SpeechResponse,
    VoiceTranscribeResponse,
)
from backend.app.voice_live import (
    audio_mime_type,
    emotion_voice_style_hint,
    synthesize_speech_audio_async,
    transcribe_audio_turn,
)
from backend.rag.db import (
    ChatMessageModel,
    ChatSessionModel,
    ChecklistModel,
    MessageChecklistModel,
    SessionChecklistModel,
    SessionLocal,
    get_db,
    init_db,
    utc_now,
)
from backend.rag.guardrails import get_canonical_url_allowlist
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.retriever import HybridRetrieverAgent
from backend.rag.sync_scheduler import run_incremental_sync, start_weekday_scheduler


def create_app(
    *,
    indexer: QdrantCloudIndexer | None = None,
    enable_scheduler: bool = True,
) -> FastAPI:
    load_dotenv(override=False)
    shared_indexer = indexer or QdrantCloudIndexer()
    checklist_engine = ChecklistEngine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db()
        get_domain_registry().reload()  # pick up admin packs / source domains now that tables exist
        db = SessionLocal()
        try:
            admin_routes.ensure_default_admin(db)
        finally:
            db.close()

        scheduler = None
        if enable_scheduler and os.getenv("DISABLE_SCHEDULER", "false").lower() != "true":
            def _scheduled_job():
                job_db = SessionLocal()
                try:
                    asyncio.run(run_incremental_sync(job_db, shared_indexer, trigger="scheduler"))
                finally:
                    job_db.close()

            scheduler = start_weekday_scheduler(_scheduled_job)

        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=False)

    app = FastAPI(
        title="Lanka Civic AI Plugin API",
        version="1.0.0",
        description="General Sri Lankan Government Superapp Chatbot Plugin (data-driven service domains)",
        lifespan=lifespan,
    )

    raw_origins = os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    allow_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["http://localhost:3000"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials="*" not in allow_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.dependency_overrides[admin_routes.get_indexer_dep] = lambda: shared_indexer
    app.include_router(admin_routes.router)
    app.include_router(citizen_routes.router)

    def _check_session_owner(sess: ChatSessionModel, citizen_id: Optional[str]) -> None:
        # Account conversations are private to that account; anonymous ones stay link-addressable.
        owner = sess.user_id or ""
        if owner.startswith("user:") and owner != citizen_owner_id(citizen_id or ""):
            raise HTTPException(status_code=404, detail="Session not found")

    @contextmanager
    def _resolve_db():
        provider = app.dependency_overrides.get(get_db, get_db)
        gen = provider()
        db = next(gen)
        try:
            yield db
        finally:
            try:
                next(gen)
            except StopIteration:
                pass

    def _load_recent_history(db: Session, session_id: str, limit: int = 10) -> List[Dict[str, str]]:
        rows = (
            db.query(ChatMessageModel)
            .filter(ChatMessageModel.session_id == session_id)
            .order_by(ChatMessageModel.created_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {"role": m.role, "content": m.content, "language": m.language}
            for m in reversed(rows)
        ]

    def _run_chat_pipeline(db: Session, req: ChatRequest, channel: str = "chat") -> ChatResponse:
        # Load last 6-10 turns of session conversation memory
        conversation_history = _load_recent_history(db, req.session_id, limit=10)

        # Sub-Agent 1: PII Gate + Pronunciation/SinGlish Normalization + Emotion + Context Resolution
        intake = analyze_user_input(
            req.message,
            preferred_language=req.language,
            conversation_history=conversation_history,
        )
        if intake.pii_blocked:
            return ChatResponse(
                session_id=req.session_id,
                answer_markdown=(
                    "For your privacy and safety, please do not share Sri Lankan National ID (NIC) numbers, "
                    "phone numbers, or email addresses in plain chat. Rephrase your question without personal identifiers."
                ),
                detected_language=intake.detected_language,
                detected_emotion=intake.detected_emotion,
                normalized_queries=intake.normalized_queries,
                citations=[],
                checklist_state=None,
                newly_struck_items=[],
                quick_replies=[],
                confidence="high",
                pii_blocked=True,
            )

        # Workflow / To-Do Checklist Triage & Chat Auto-Strike (scoped to current turn text)
        checklist_state, newly_struck, triage_prompt, quick_replies = checklist_engine.process_turn(
            db,
            session_id=req.session_id,
            user_text=intake.current_turn_en or intake.normalized_queries.en,
            language=intake.detected_language,
            domain_hint=intake.domain_hint,
            source_channel="voice" if channel == "voice" else "chat",
        )

        # Sub-Agent 2: Language-Routed Hybrid Search (Qdrant Cloud + Proxy-Pointer + Rerank)
        retriever = HybridRetrieverAgent(shared_indexer.client)
        if intake.needs:
            sections, confidence = retriever.retrieve_needs(
                db, needs=intake.needs, primary_language=intake.detected_language
            )
        else:
            sections, confidence = retriever.retrieve(
                db,
                queries_by_lang={
                    "en": intake.normalized_queries.en,
                    "si": intake.normalized_queries.si,
                    "ta": intake.normalized_queries.ta,
                },
                primary_language=intake.detected_language,
                domain_filter=intake.domain_hint,
                status_filter="active",
            )

        # Sub-Agent 3: Emotion-Aware Empathetic Output + Canonical URL Allowlist + Multi-turn Context
        allowlist = get_canonical_url_allowlist(db)
        answer_md, citations = synthesize_empathetic_answer(
            user_query=req.message,
            target_language=intake.detected_language,
            emotion=intake.detected_emotion,
            sections=sections,
            confidence=confidence,
            url_allowlist=allowlist,
            triage_prompt=triage_prompt,
            conversation_history=conversation_history,
        )

        # Add the actions this answer gives that the fixed checklist lacks (e.g. pension after a death)
        if sections and confidence != "insufficient_evidence":
            checklist_state, newly_struck = checklist_engine.extend_from_answer(
                db,
                session_id=req.session_id,
                turn_state=checklist_state,
                turn_struck=newly_struck,
                awaiting_triage=bool(triage_prompt),
                user_message=intake.current_turn_en or req.message,
                answer_markdown=answer_md,
                earlier_answers=[m["content"] for m in conversation_history if m["role"] == "assistant"][-3:],
                sections=sections,
                language=intake.detected_language,
                domain_hint=intake.domain_hint,
                source_channel="voice" if channel == "voice" else "chat",
            )
        elif checklist_state and not newly_struck and checklist_engine.is_linked(db, checklist_state.checklist_id):
            checklist_state = None  # unanswered question: don't attach the list of an earlier matter
        if newly_struck:
            answer_md += f"\n\n{struck_notice(intake.detected_language, len(newly_struck))}"

        # Persist conversation thread & message history for multi-chat support
        sess = db.query(ChatSessionModel).filter(ChatSessionModel.session_id == req.session_id).first()
        if not sess:
            sess = ChatSessionModel(session_id=req.session_id, title=req.message.strip()[:60] or "New Conversation")
            db.add(sess)
        elif sess.title == "New Conversation" and req.message.strip():
            sess.title = req.message.strip()[:60]
        now_user = utc_now()
        now_assistant = now_user + timedelta(microseconds=1)
        sess.updated_at = now_assistant

        db.add(
            ChatMessageModel(
                id=f"msg_{uuid.uuid4().hex[:12]}",
                session_id=req.session_id,
                role="user",
                content=req.message,
                language=intake.detected_language,
                emotion=intake.detected_emotion,
                citations_json="[]",
                created_at=now_user,
            )
        )
        assistant_message_id = f"msg_{uuid.uuid4().hex[:12]}"
        if checklist_state and checklist_state.checklist_id:
            db.add(
                MessageChecklistModel(
                    message_id=assistant_message_id,
                    session_id=req.session_id,
                    checklist_id=checklist_state.checklist_id,
                )
            )
        db.add(
            ChatMessageModel(
                id=assistant_message_id,
                session_id=req.session_id,
                role="assistant",
                content=answer_md,
                language=intake.detected_language,
                emotion=intake.detected_emotion,
                citations_json=json.dumps([c.model_dump() for c in citations]),
                created_at=now_assistant,
            )
        )
        db.commit()

        return ChatResponse(
            session_id=req.session_id,
            answer_markdown=answer_md,
            detected_language=intake.detected_language,
            detected_emotion=intake.detected_emotion,
            normalized_queries=intake.normalized_queries,
            citations=citations,
            checklist_state=checklist_state,
            newly_struck_items=newly_struck,
            quick_replies=quick_replies,
            confidence=confidence,  # type: ignore[arg-type]
            pii_blocked=False,
        )

    @app.get("/health")
    def health():
        return {"status": "ok", "vector_store": "qdrant_cloud_or_memory"}

    @app.post("/api/v1/plugin/sessions", response_model=SessionCreateResponse)
    def create_session(
        req: Optional[SessionCreateRequest] = Body(default=None),
        citizen_id: Optional[str] = Depends(optional_citizen),
        db: Session = Depends(get_db),
    ):
        sid = f"sess_{uuid.uuid4().hex[:12]}"
        title = (req.title if req and req.title else None) or "New Conversation"
        if citizen_id:
            user_id = citizen_owner_id(citizen_id)
        else:
            user_id = req.user_id if req else None
            if user_id and user_id.startswith("user:"):
                user_id = None  # an anonymous caller can't file a chat under someone's account
        db.add(ChatSessionModel(session_id=sid, user_id=user_id, title=title))
        db.commit()
        return SessionCreateResponse(
            session_id=sid,
            title=title,
            greeting_markdown=(
                "Ayubowan / Vanakkam / Welcome. Ask any Sri Lankan government service question in English, "
                "Sinhala, Tamil, or SinGlish/TanGlish—or upload a document or voice note."
            ),
            quick_replies=get_domain_registry().starter_prompts()[:4],
        )

    @app.get("/api/v1/plugin/sessions", response_model=List[ChatSessionSummary])
    def list_sessions(
        user_id: Optional[str] = Query(default=None),
        citizen_id: Optional[str] = Depends(optional_citizen),
        db: Session = Depends(get_db),
    ):
        # A signed-in citizen sees their account's conversations; account ids can't be listed anonymously.
        if citizen_id:
            user_id = citizen_owner_id(citizen_id)
        elif user_id and user_id.startswith("user:"):
            return []
        # Only ever list one user's conversations: without a user_id (the frontend sends an anonymous
        # per-browser id) there is nothing to scope by, so return nothing rather than everyone's chats.
        if not user_id:
            return []
        rows = (
            db.query(ChatSessionModel)
            .filter(ChatSessionModel.user_id == user_id)
            .order_by(ChatSessionModel.updated_at.desc())
            .limit(50)
            .all()
        )
        summaries: List[ChatSessionSummary] = []
        for s in rows:
            msg_count = db.query(ChatMessageModel).filter(ChatMessageModel.session_id == s.session_id).count()
            cl = checklist_engine.load_display_state(db, s.session_id)
            summaries.append(
                ChatSessionSummary(
                    session_id=s.session_id,
                    title=s.title,
                    updated_at=s.updated_at.isoformat(),
                    message_count=msg_count,
                    pathway_label=cl.pathway_label if cl else None,
                )
            )
        return summaries

    @app.get("/api/v1/plugin/sessions/{session_id}", response_model=ChatSessionDetailResponse)
    def get_session_history(
        session_id: str,
        citizen_id: Optional[str] = Depends(optional_citizen),
        db: Session = Depends(get_db),
    ):
        sess = db.query(ChatSessionModel).filter(ChatSessionModel.session_id == session_id).first()
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found")
        _check_session_owner(sess, citizen_id)
        msgs = (
            db.query(ChatMessageModel)
            .filter(ChatMessageModel.session_id == session_id)
            .order_by(ChatMessageModel.created_at.asc())
            .all()
        )
        checklists = [checklist_engine.display(cl) for cl in checklist_engine.load_lists(db, session_id)]
        links = {
            row.message_id: row.checklist_id
            for row in db.query(MessageChecklistModel).filter(MessageChecklistModel.session_id == session_id)
        }
        answers = [m for m in msgs if m.role == "assistant"]
        if checklists and answers and not links:  # saved before lists were linked to messages
            links[answers[-1].id] = checklists[-1].checklist_id
        history = [
            ChatHistoryMessage(
                id=m.id,
                role=m.role,  # type: ignore[arg-type]
                content=m.content,
                language=m.language,  # type: ignore[arg-type]
                emotion=m.emotion,  # type: ignore[arg-type]
                citations=[Citation.model_validate(c) for c in json.loads(m.citations_json or "[]")],
                checklist_id=links.get(m.id),
                created_at=m.created_at.isoformat(),
            )
            for m in msgs
        ]
        return ChatSessionDetailResponse(
            session_id=sess.session_id,
            title=sess.title,
            messages=history,
            checklist_state=checklist_engine.load_display_state(db, session_id),
            checklists=checklists,
        )

    @app.delete("/api/v1/plugin/sessions/{session_id}")
    def delete_session(
        session_id: str,
        citizen_id: Optional[str] = Depends(optional_citizen),
        db: Session = Depends(get_db),
    ):
        sess = db.query(ChatSessionModel).filter(ChatSessionModel.session_id == session_id).first()
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found")
        _check_session_owner(sess, citizen_id)
        for model in (ChatMessageModel, MessageChecklistModel, ChecklistModel, SessionChecklistModel):
            db.query(model).filter(model.session_id == session_id).delete()
        db.delete(sess)
        db.commit()
        return {"deleted": session_id}

    @app.post("/api/v1/plugin/chat", response_model=ChatResponse)
    async def chat(
        req: ChatRequest,
        tts: bool = Query(default=False),
        db: Session = Depends(get_db),
    ):
        resp = _run_chat_pipeline(db, req, channel=req.channel)
        if tts or req.tts:
            resp.audio_base64 = await synthesize_speech_audio_async(
                resp.answer_markdown,
                language=resp.detected_language,
                emotion=resp.detected_emotion,
            )
        return resp

    @app.post("/api/v1/plugin/documents/analyze", response_model=DocumentAnalyzeResponse)
    async def analyze_document(
        session_id: str = Form(...),
        file: UploadFile = File(...),
        db: Session = Depends(get_db),
    ):
        raw_bytes = await file.read()
        filename = file.filename or "attachment"
        doc_type, summary, missing_fields = classify_and_extract_attachment(
            raw_bytes, filename, file.content_type or ""
        )
        state, newly_struck = checklist_engine.strike_by_document(
            db, session_id=session_id, detected_doc_type=doc_type, summary_note=summary
        )
        msg = (
            f"Verified **{doc_type}** from `{filename}` and marked {len(newly_struck)} checklist step(s) complete."
            if newly_struck
            else f"Reviewed `{filename}` ({doc_type}). {summary}"
        )
        if missing_fields:
            msg += f" Note: Please verify missing/incomplete items: {'; '.join(missing_fields)}."
        return DocumentAnalyzeResponse(
            session_id=session_id,
            filename=filename,
            detected_doc_type=doc_type,
            extracted_summary=summary,
            missing_fields=missing_fields,
            checklist_state=state,
            newly_struck_items=newly_struck,
            assistant_message=msg,
        )

    @app.patch("/api/v1/plugin/checklist/{session_id}/toggle", response_model=ChecklistState)
    def toggle_checklist(session_id: str, req: ChecklistToggleRequest, db: Session = Depends(get_db)):
        state = checklist_engine.toggle_step(
            db, session_id=session_id, step_id=req.step_id, completed=req.completed, checklist_id=req.checklist_id
        )
        if not state:
            raise HTTPException(status_code=404, detail="No active checklist for session")
        return state

    @app.post("/api/v1/plugin/voice/transcribe", response_model=VoiceTranscribeResponse)
    async def voice_transcribe(
        language: str = Form("auto"),
        audio: UploadFile = File(...),
    ):
        """Transcribe only: the citizen confirms/edits the transcript, then sends it once via /chat
        (channel="voice", tts=true). Nothing is answered or saved here."""
        audio_bytes = await audio.read()
        if not audio_bytes:
            raise HTTPException(status_code=422, detail="Empty audio upload")
        transcript, lang_hint = await asyncio.to_thread(
            transcribe_audio_turn,
            audio_bytes,
            audio.content_type or "audio/webm",
            language,
        )
        if lang_hint not in ("en", "si", "ta", "auto"):
            lang_hint = "auto"
        return VoiceTranscribeResponse(transcript=transcript, language=lang_hint)  # type: ignore[arg-type]

    @app.post("/api/v1/plugin/speech", response_model=SpeechResponse)
    async def speech(req: SpeechRequest):
        """On-demand Sri Lankan-accent speech (Gemini Live, Gemini-TTS fallback) for any answer."""
        audio_b64 = await synthesize_speech_audio_async(req.text, language=req.language, emotion=req.emotion)
        return SpeechResponse(audio_base64=audio_b64, mime_type=audio_mime_type(audio_b64))

    @app.post("/api/v1/plugin/voice/turn")
    async def voice_turn(
        session_id: str = Form(...),
        language: str = Form("auto"),
        audio: UploadFile = File(...),
        db: Session = Depends(get_db),
    ):
        audio_bytes = await audio.read()
        transcript, lang_hint = transcribe_audio_turn(
            audio_bytes, mime_type=audio.content_type or "audio/webm", language_hint=language
        )
        req = ChatRequest(session_id=session_id, message=transcript, language=lang_hint)  # type: ignore[arg-type]
        chat_resp = _run_chat_pipeline(db, req, channel="voice")
        chat_resp.audio_base64 = await synthesize_speech_audio_async(
            chat_resp.answer_markdown,
            language=chat_resp.detected_language,
            emotion=chat_resp.detected_emotion,
        )
        return {
            "transcript": transcript,
            "voice_style_hint": emotion_voice_style_hint(chat_resp.detected_emotion),
            "chat_response": chat_resp.model_dump(),
        }

    @app.websocket("/api/v1/plugin/voice")
    async def voice_websocket(ws: WebSocket):
        await ws.accept()
        session_id = f"sess_{uuid.uuid4().hex[:8]}"
        language = "auto"
        mime_type = "audio/webm"
        audio_buffer = bytearray()
        streaming_mode = False

        async def _handle_transcript_turn(transcript_text: str, lang_code: str, active_sid: str) -> None:
            with _resolve_db() as db:
                resp = _run_chat_pipeline(
                    db,
                    ChatRequest(session_id=active_sid, message=transcript_text, language=lang_code),  # type: ignore[arg-type]
                    channel="voice",
                )
            audio_b64 = await synthesize_speech_audio_async(
                resp.answer_markdown,
                language=resp.detected_language,
                emotion=resp.detected_emotion,
            )
            resp.audio_base64 = audio_b64
            style_hint = emotion_voice_style_hint(resp.detected_emotion)
            if audio_b64:
                await ws.send_json(
                    {
                        "type": "audio",
                        "payload": {
                            "session_id": active_sid,
                            "audio_base64": audio_b64,
                            "mime_type": "audio/wav",
                            "voice_style_hint": style_hint,
                        },
                    }
                )
            await ws.send_json(
                {
                    "type": "response",
                    "voice_style_hint": style_hint,
                    "payload": resp.model_dump(),
                }
            )

        async def _handle_audio_turn(raw_audio: bytes, active_mime: str, lang_code: str, active_sid: str) -> None:
            transcript_text, resolved_lang = transcribe_audio_turn(
                raw_audio, mime_type=active_mime, language_hint=lang_code
            )
            await ws.send_json(
                {
                    "type": "transcript",
                    "payload": {
                        "session_id": active_sid,
                        "transcript": transcript_text,
                        "language": resolved_lang,
                    },
                }
            )
            await _handle_transcript_turn(transcript_text, resolved_lang, active_sid)

        try:
            while True:
                frame = await ws.receive()
                if frame.get("type") == "websocket.disconnect":
                    break

                raw_bytes = frame.get("bytes")
                if raw_bytes is not None:
                    if streaming_mode:
                        audio_buffer.extend(raw_bytes)
                        continue
                    await _handle_audio_turn(raw_bytes, mime_type, language, session_id)
                    continue

                text_data = frame.get("text")
                if text_data is None:
                    continue

                try:
                    msg = json.loads(text_data)
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "payload": "Invalid JSON message"})
                    continue

                session_id = msg.get("session_id") or session_id
                language = msg.get("language") or language
                mime_type = msg.get("mime_type") or mime_type
                msg_type = (msg.get("type") or "").lower()

                if msg_type == "start":
                    audio_buffer.clear()
                    streaming_mode = True
                    await ws.send_json({"type": "ready", "payload": {"session_id": session_id}})
                    continue

                if msg_type in ("audio_chunk", "audio") or "audio_base64" in msg:
                    b64_payload = msg.get("audio_base64") or msg.get("payload") or ""
                    try:
                        chunk_bytes = base64.b64decode(b64_payload)
                    except Exception:
                        await ws.send_json({"type": "error", "payload": "Invalid base64 audio payload"})
                        continue
                    audio_buffer.extend(chunk_bytes)
                    is_final = msg.get("is_final", msg_type != "audio_chunk")
                    if not is_final:
                        continue
                    buffered = bytes(audio_buffer)
                    audio_buffer.clear()
                    streaming_mode = False
                    if not buffered:
                        await ws.send_json({"type": "error", "payload": "Empty audio payload"})
                        continue
                    await _handle_audio_turn(buffered, mime_type, language, session_id)
                    continue

                if msg_type in ("end", "commit", "stop"):
                    streaming_mode = False
                    buffered = bytes(audio_buffer)
                    audio_buffer.clear()
                    if not buffered:
                        await ws.send_json({"type": "error", "payload": "No audio buffered before end"})
                        continue
                    await _handle_audio_turn(buffered, mime_type, language, session_id)
                    continue

                transcript = (msg.get("transcript") or "").strip()
                if not transcript:
                    await ws.send_json({"type": "error", "payload": "Provide transcript or audio turn"})
                    continue
                await ws.send_json(
                    {
                        "type": "transcript",
                        "payload": {
                            "session_id": session_id,
                            "transcript": transcript,
                            "language": language,
                        },
                    }
                )
                await _handle_transcript_turn(transcript, language, session_id)
        except WebSocketDisconnect:
            return

    @app.get("/api/v1/plugin/eval/metrics", response_model=EvalMetricsResponse)
    def eval_metrics():
        # Reads latest eval/results.json if run_eval.py has been executed; else returns target structure
        import json
        from pathlib import Path

        res_path = Path("eval/results.json")
        if res_path.exists():
            return EvalMetricsResponse.model_validate(json.loads(res_path.read_text(encoding="utf-8")))
        return EvalMetricsResponse(
            dataset_name="Golden Death & Multi-Domain Eval (Run eval/run_eval.py to populate)",
            query_count=0,
            baseline_flat_vector=EvalMetricsBucket(
                recall_at_5=0.0, pronunciation_recall=0.0, citation_faithfulness=0.0, p95_latency_ms=0.0
            ),
            lanka_civic_hybrid=EvalMetricsBucket(
                recall_at_5=0.0, pronunciation_recall=0.0, citation_faithfulness=0.0, p95_latency_ms=0.0
            ),
        )

    return app


app = create_app()
