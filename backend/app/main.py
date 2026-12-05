"""FastAPI entry point for Lanka Civic AI Superapp Plugin & Admin Gateway."""

import asyncio
from contextlib import asynccontextmanager
import os
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.app import admin_routes
from backend.app.agents.intake_agent import analyze_user_input
from backend.app.agents.output_agent import synthesize_empathetic_answer
from backend.app.checklist_engine import ChecklistEngine
from backend.app.doc_analyzer import classify_and_extract_attachment
from backend.app.schemas import (
    ChatRequest,
    ChatResponse,
    ChecklistState,
    ChecklistToggleRequest,
    DocumentAnalyzeResponse,
    EvalMetricsBucket,
    EvalMetricsResponse,
    SessionCreateResponse,
)
from backend.app.voice_live import emotion_voice_style_hint, transcribe_audio_turn
from backend.rag.db import SessionLocal, get_db, init_db
from backend.rag.guardrails import get_canonical_url_allowlist
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.retriever import HybridRetrieverAgent
from backend.rag.sync_scheduler import run_incremental_sync, start_weekday_scheduler


def create_app(
    *,
    indexer: QdrantCloudIndexer | None = None,
    enable_scheduler: bool = True,
) -> FastAPI:
    shared_indexer = indexer or QdrantCloudIndexer()
    checklist_engine = ChecklistEngine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db()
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
                    asyncio.run(run_incremental_sync(job_db, shared_indexer))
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
        description="General Sri Lankan Government Superapp Chatbot Plugin (Phase 1: Death Process)",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.dependency_overrides[admin_routes.get_indexer_dep] = lambda: shared_indexer
    app.include_router(admin_routes.router)

    def _run_chat_pipeline(db: Session, req: ChatRequest, channel: str = "chat") -> ChatResponse:
        # Sub-Agent 1: PII Gate + Pronunciation/SinGlish Normalization + Emotion
        intake = analyze_user_input(req.message, preferred_language=req.language)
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
                checklist_state=checklist_engine.load_session_state(db, req.session_id),
                newly_struck_items=[],
                quick_replies=[],
                confidence="high",
                pii_blocked=True,
            )

        # Workflow / To-Do Checklist Triage & Chat Auto-Strike
        checklist_state, newly_struck, triage_prompt, quick_replies = checklist_engine.process_turn(
            db,
            session_id=req.session_id,
            user_text=intake.normalized_queries.en,
            language=intake.detected_language,
            domain_hint=intake.domain_hint,
            source_channel="voice" if channel == "voice" else "chat",
        )

        # Sub-Agent 2: Language-Routed Hybrid Search (Qdrant Cloud + Proxy-Pointer + Rerank)
        retriever = HybridRetrieverAgent(shared_indexer.client)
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

        # Sub-Agent 3: Emotion-Aware Empathetic Output + Canonical URL Allowlist
        allowlist = get_canonical_url_allowlist(db)
        answer_md, citations = synthesize_empathetic_answer(
            user_query=req.message,
            target_language=intake.detected_language,
            emotion=intake.detected_emotion,
            sections=sections,
            confidence=confidence,
            url_allowlist=allowlist,
            triage_prompt=triage_prompt,
            newly_struck_items=newly_struck,
        )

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
    def create_session():
        return SessionCreateResponse(
            session_id=f"sess_{uuid.uuid4().hex[:12]}",
            greeting_markdown=(
                "Ayubowan / Vanakkam / Welcome. Ask any Sri Lankan government service question in English, "
                "Sinhala, Tamil, or SinGlish/TanGlish—or upload a document or voice note."
            ),
            quick_replies=[
                "Death registration process",
                "Died at Home (Natural)",
                "Died at Hospital",
            ],
        )

    @app.post("/api/v1/plugin/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, db: Session = Depends(get_db)):
        return _run_chat_pipeline(db, req, channel="chat")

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
            db, session_id=session_id, step_id=req.step_id, completed=req.completed
        )
        if not state:
            raise HTTPException(status_code=404, detail="No active checklist for session")
        return state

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
        return {
            "transcript": transcript,
            "voice_style_hint": emotion_voice_style_hint(chat_resp.detected_emotion),
            "chat_response": chat_resp.model_dump(),
        }

    @app.websocket("/api/v1/plugin/voice")
    async def voice_websocket(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                msg = await ws.receive_json()
                session_id = msg.get("session_id", f"sess_{uuid.uuid4().hex[:8]}")
                transcript = msg.get("transcript", "")
                lang = msg.get("language", "auto")
                if not transcript:
                    await ws.send_json({"type": "error", "payload": "Provide transcript or audio turn"})
                    continue
                db = SessionLocal()
                try:
                    resp = _run_chat_pipeline(
                        db, ChatRequest(session_id=session_id, message=transcript, language=lang), channel="voice"
                    )
                    await ws.send_json(
                        {
                            "type": "response",
                            "voice_style_hint": emotion_voice_style_hint(resp.detected_emotion),
                            "payload": resp.model_dump(),
                        }
                    )
                finally:
                    db.close()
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
