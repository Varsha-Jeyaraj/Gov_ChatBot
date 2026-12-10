"""JWT-protected Admin API routes for managing URLs, documents, weekday sync, and changelog."""

from datetime import datetime, timedelta
import json
import logging
import os
from typing import List, Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.auth import create_access_token, hash_password, require_admin, verify_password
from backend.app.domain_registry import get_domain_registry, validate_pack
from backend.app.schemas import (
    AddUrlSourceRequest,
    AdminLoginRequest,
    AdminLoginResponse,
    FactChangelogEntry,
    KnowledgeSource,
    SyncStatusResponse,
    SyncTriggerRequest,
)
from backend.rag.db import (
    AdminUserModel,
    FactChangelogModel,
    ParentSectionModel,
    SourceRecord,
    SyncRunModel,
    WorkflowPackModel,
    get_db,
)
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.ingestion_service import ingest_pdf_bytes_source, ingest_url_source
from backend.rag.sync_scheduler import run_incremental_sync

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])
_LOGGER = logging.getLogger(__name__)

_LAST_SYNC_METRICS = {
    "last_run_at": None,
    "docs_checked": 0,
    "docs_unchanged": 0,
    "docs_fact_updated": 0,
}


def get_indexer_dep() -> QdrantCloudIndexer:
    # Overridden in main.py via app.state or dependency override
    return QdrantCloudIndexer()


def ensure_default_admin(db: Session) -> None:
    email = os.getenv("ADMIN_EMAIL", "admin@lankacivic.lk")
    if not db.query(AdminUserModel).filter(AdminUserModel.email == email).first():
        pw = os.getenv("ADMIN_PASSWORD", "admin123")
        if pw in ("admin123", "change-me-strong-password"):
            _LOGGER.warning("Default ADMIN_PASSWORD in use; update ADMIN_PASSWORD in .env before deployment.")
        db.add(AdminUserModel(email=email, password_hash=hash_password(pw)))
        db.commit()


def _next_weekday_run_iso() -> str:
    tz = ZoneInfo(os.getenv("APP_TIMEZONE", "Asia/Colombo"))
    hour = int(os.getenv("SYNC_CRON_HOUR", "2"))
    minute = int(os.getenv("SYNC_CRON_MINUTE", "0"))
    now = datetime.now(tz)
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:  # Skip Saturday (5) & Sunday (6)
        candidate += timedelta(days=1)
    return candidate.isoformat()


@router.post("/login", response_model=AdminLoginResponse)
def admin_login(req: AdminLoginRequest, db: Session = Depends(get_db)):
    ensure_default_admin(db)
    user = db.query(AdminUserModel).filter(AdminUserModel.email == req.email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    token, expires_in = create_access_token(user.email)
    return AdminLoginResponse(access_token=token, expires_in=expires_in)


@router.get("/sources", response_model=List[KnowledgeSource])
def list_sources(_admin: str = Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.query(SourceRecord).order_by(SourceRecord.domain, SourceRecord.id).all()
    return [
        KnowledgeSource(
            id=r.id,
            url=r.url,
            filename=r.filename,
            title=r.title,
            domain=r.domain,
            language=r.language,  # type: ignore[arg-type]
            doc_type=r.doc_type,  # type: ignore[arg-type]
            status=r.status,  # type: ignore[arg-type]
            chunk_count=r.chunk_count,
            last_crawled_at=r.last_crawled_at.isoformat() if r.last_crawled_at else None,
            clean_text_hash=r.clean_text_hash,
        )
        for r in rows
    ]


@router.post("/sources", response_model=KnowledgeSource)
async def add_url_source(
    req: AddUrlSourceRequest,
    _admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
    indexer: QdrantCloudIndexer = Depends(get_indexer_dep),
):
    result = await ingest_url_source(
        db,
        indexer,
        url=req.url,
        title=req.title,
        department=req.department,
        domain=req.domain,
        language=req.language,
        doc_type=req.doc_type,
        effective_from=req.effective_from,
    )
    get_domain_registry().reload(db)  # a new domain tag becomes routable immediately
    row = db.query(SourceRecord).filter(SourceRecord.id == result.source_id).first()
    return KnowledgeSource(
        id=row.id,
        url=row.url,
        filename=row.filename,
        title=row.title,
        domain=row.domain,
        language=row.language,  # type: ignore[arg-type]
        doc_type=row.doc_type,  # type: ignore[arg-type]
        status=row.status,  # type: ignore[arg-type]
        chunk_count=row.chunk_count,
        last_crawled_at=row.last_crawled_at.isoformat() if row.last_crawled_at else None,
        clean_text_hash=row.clean_text_hash,
    )


@router.post("/documents", response_model=KnowledgeSource)
async def upload_admin_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    department: str = Form("Government of Sri Lanka"),
    domain: str = Form("general"),
    language: str = Form("en"),
    effective_from: Optional[str] = Form(None),
    _admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
    indexer: QdrantCloudIndexer = Depends(get_indexer_dep),
):
    raw_bytes = await file.read()
    filename = file.filename or "document.pdf"
    if filename.lower().endswith(".pdf"):
        result = ingest_pdf_bytes_source(
            db,
            indexer,
            pdf_bytes=raw_bytes,
            filename=filename,
            title=title,
            department=department,
            domain=domain,
            language=language,
            effective_from=effective_from,
        )
    else:
        from backend.rag.ingestion_service import ingest_markdown_source

        result = ingest_markdown_source(
            db,
            indexer,
            filename=filename,
            title=title,
            department=department,
            domain=domain,
            language=language,
            doc_type="docx",
            markdown_text=raw_bytes.decode("utf-8", errors="replace"),
            effective_from=effective_from,
        )

    get_domain_registry().reload(db)  # a new domain tag becomes routable immediately
    row = db.query(SourceRecord).filter(SourceRecord.id == result.source_id).first()
    return KnowledgeSource(
        id=row.id,
        url=row.url,
        filename=row.filename,
        title=row.title,
        domain=row.domain,
        language=row.language,  # type: ignore[arg-type]
        doc_type=row.doc_type,  # type: ignore[arg-type]
        status=row.status,  # type: ignore[arg-type]
        chunk_count=row.chunk_count,
        last_crawled_at=row.last_crawled_at.isoformat() if row.last_crawled_at else None,
        clean_text_hash=row.clean_text_hash,
    )


@router.delete("/sources/{source_id}")
def delete_source(
    source_id: str,
    _admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
    indexer: QdrantCloudIndexer = Depends(get_indexer_dep),
):
    row = db.query(SourceRecord).filter(SourceRecord.id == source_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Source not found")
    indexer.delete_source_vectors(source_id=source_id, language=row.language)
    db.query(ParentSectionModel).filter(ParentSectionModel.source_id == source_id).delete()
    db.delete(row)
    db.commit()
    get_domain_registry().reload(db)
    return {"deleted": source_id}


@router.get("/sync/status", response_model=SyncStatusResponse)
def sync_status(_admin: str = Depends(require_admin), db: Session = Depends(get_db)):
    # Read the latest run from the DB: scheduled runs may happen in another process/instance
    # (e.g. a Cloud Run Job), so in-memory metrics alone would show nothing.
    metrics = dict(_LAST_SYNC_METRICS)
    latest = db.query(SyncRunModel).order_by(SyncRunModel.ran_at.desc()).first()
    if latest is not None:
        metrics.update(
            last_run_at=latest.ran_at.isoformat(),
            docs_checked=latest.docs_checked,
            docs_unchanged=latest.docs_unchanged,
            docs_fact_updated=latest.docs_fact_updated,
        )
    return SyncStatusResponse(
        schedule="Mon-Fri 02:00 Asia/Colombo (Weekends Skipped)",
        weekends_skipped=True,
        last_run_at=metrics["last_run_at"],
        next_run_at=_next_weekday_run_iso(),
        docs_checked=metrics["docs_checked"],
        docs_unchanged=metrics["docs_unchanged"],
        docs_fact_updated=metrics["docs_fact_updated"],
    )


@router.post("/sync/trigger", response_model=SyncStatusResponse)
async def trigger_sync(
    req: Optional[SyncTriggerRequest] = None,
    _admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
    indexer: QdrantCloudIndexer = Depends(get_indexer_dep),
):
    sim = None
    if req and req.simulated_source_id and req.simulated_new_markdown:
        sim = {"source_id": req.simulated_source_id, "new_markdown": req.simulated_new_markdown}
    stats = await run_incremental_sync(db, indexer, simulated_override=sim, trigger="admin")
    _LAST_SYNC_METRICS["last_run_at"] = stats["ran_at"]
    _LAST_SYNC_METRICS["docs_checked"] = stats["docs_checked"]
    _LAST_SYNC_METRICS["docs_unchanged"] = stats["docs_unchanged"]
    _LAST_SYNC_METRICS["docs_fact_updated"] = stats["docs_fact_updated"]
    return sync_status(_admin=_admin, db=db)


@router.get("/sync/changelog", response_model=List[FactChangelogEntry])
def sync_changelog(_admin: str = Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.query(FactChangelogModel).order_by(FactChangelogModel.detected_at.desc()).limit(50).all()
    return [
        FactChangelogEntry(
            id=r.id,
            source_id=r.source_id,
            domain=r.domain,
            summary=r.summary,
            detected_at=r.detected_at.isoformat(),
            old_version_status="superseded",
        )
        for r in rows
    ]


# --------------------------------------------------------------------------- service domains
# A new service needs only data: sources tagged with a domain (above) and, optionally, a domain
# pack (routing keywords, triage checklist, document checks). See backend/app/domain_registry.py.


@router.get("/domains")
def list_domains(_admin: str = Depends(require_admin), db: Session = Depends(get_db)):
    """Every service domain the chatbot knows: from domain packs and from ingested sources."""
    registry = get_domain_registry()
    registry.reload(db)
    return registry.domain_catalog()


@router.get("/workflows")
def list_workflow_packs(_admin: str = Depends(require_admin), db: Session = Depends(get_db)):
    registry = get_domain_registry()
    registry.reload(db)
    return [
        {**pack, "pack_origin": registry.pack_origin(pack["workflow_id"])}
        for pack in registry.packs()
    ]


@router.get("/workflows/{workflow_id}")
def get_workflow_pack(workflow_id: str, _admin: str = Depends(require_admin)):
    pack = get_domain_registry().get(workflow_id)
    if not pack:
        raise HTTPException(status_code=404, detail="Domain pack not found")
    return pack


@router.put("/workflows/{workflow_id}")
def upsert_workflow_pack(
    workflow_id: str,
    pack: dict = Body(...),
    _admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Create or replace a domain pack (overrides a data/workflows/*.json pack with the same id)."""
    pack = {**pack, "workflow_id": workflow_id}
    try:
        clean = validate_pack(pack)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    row = db.query(WorkflowPackModel).filter(WorkflowPackModel.workflow_id == workflow_id).first()
    if not row:
        row = WorkflowPackModel(workflow_id=workflow_id)
        db.add(row)
    row.domain = clean["domain"]
    row.pack_json = json.dumps(clean, ensure_ascii=False)
    db.commit()
    get_domain_registry().reload(db)
    return clean


@router.delete("/workflows/{workflow_id}")
def delete_workflow_pack(
    workflow_id: str,
    _admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Delete an admin-uploaded pack (file packs in data/workflows/ are managed in the codebase)."""
    row = db.query(WorkflowPackModel).filter(WorkflowPackModel.workflow_id == workflow_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="No admin-uploaded pack with this id")
    db.delete(row)
    db.commit()
    get_domain_registry().reload(db)
    return {"deleted": workflow_id}
