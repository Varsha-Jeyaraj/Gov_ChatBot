"""Relational persistence (Neon/Supabase Postgres or SQLite) for Proxy-Pointer & metadata."""

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

# The engine below is built at import time - before backend.app.main.create_app() runs its own
# load_dotenv() - so load the repo .env here, or a plain `uvicorn backend.app.main:app` would
# silently fall back to SQLite instead of Neon. override=False: real env vars (and the test
# suite's conftest.py pins) always win over .env.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

Base = declarative_base()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SourceRecord(Base):
    __tablename__ = "sources"

    id = Column(String(64), primary_key=True)
    url = Column(String(1024), nullable=True, index=True)
    filename = Column(String(512), nullable=True)
    title = Column(String(512), nullable=False)
    department = Column(String(256), nullable=False, default="Government of Sri Lanka")
    domain = Column(String(128), nullable=False, default="general", index=True)
    language = Column(String(8), nullable=False, default="en", index=True)
    doc_type = Column(String(16), nullable=False, default="html")
    status = Column(String(32), nullable=False, default="active", index=True)
    effective_from = Column(String(32), nullable=False, default="2024-01-01")
    clean_text_hash = Column(String(128), nullable=True)
    etag = Column(String(256), nullable=True)
    last_modified = Column(String(256), nullable=True)
    last_markdown = Column(Text, nullable=True)
    chunk_count = Column(Integer, nullable=False, default=0)
    last_crawled_at = Column(DateTime(timezone=True), nullable=True)


class ParentSectionModel(Base):
    __tablename__ = "parent_sections"

    node_id = Column(String(64), primary_key=True)
    source_id = Column(String(64), nullable=False, index=True)
    domain = Column(String(128), nullable=False, index=True)
    language = Column(String(8), nullable=False, index=True)
    title = Column(String(512), nullable=False)
    breadcrumb = Column(String(1024), nullable=False)
    full_markdown = Column(Text, nullable=False)
    source_url = Column(String(1024), nullable=False)
    effective_from = Column(String(32), nullable=False)
    effective_to = Column(String(32), nullable=True)
    superseded_by = Column(String(64), nullable=True)
    status = Column(String(32), nullable=False, default="active", index=True)
    page_no = Column(Integer, nullable=False, default=1)


class FactChangelogModel(Base):
    __tablename__ = "fact_changelog"

    id = Column(String(64), primary_key=True)
    source_id = Column(String(64), nullable=False, index=True)
    domain = Column(String(128), nullable=False)
    summary = Column(Text, nullable=False)
    detected_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    old_version_status = Column(String(32), nullable=False, default="superseded")


class SessionChecklistModel(Base):
    __tablename__ = "session_checklists"

    session_id = Column(String(64), primary_key=True)
    workflow_id = Column(String(128), nullable=True)
    pathway_id = Column(String(128), nullable=True)
    state_json = Column(Text, nullable=False, default="{}")
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class ChecklistModel(Base):
    """Every To-Do list of a session, one per matter. session_checklists holds the active one."""

    __tablename__ = "checklists"

    checklist_id = Column(String(64), primary_key=True)
    session_id = Column(String(64), nullable=False, index=True)
    workflow_id = Column(String(128), nullable=True)
    state_json = Column(Text, nullable=False, default="{}")
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class MessageChecklistModel(Base):
    """Which To-Do list an assistant message opens (messages about the same matter share one)."""

    __tablename__ = "message_checklists"

    message_id = Column(String(64), primary_key=True)
    session_id = Column(String(64), nullable=False, index=True)
    checklist_id = Column(String(64), nullable=False, index=True)


class ChatSessionModel(Base):
    __tablename__ = "chat_sessions"

    session_id = Column(String(64), primary_key=True)
    user_id = Column(String(128), nullable=True, index=True)
    title = Column(String(256), nullable=False, default="New Conversation")
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class ChatMessageModel(Base):
    __tablename__ = "chat_messages"

    id = Column(String(64), primary_key=True)
    session_id = Column(String(64), nullable=False, index=True)
    role = Column(String(16), nullable=False)  # "user" | "assistant"
    content = Column(Text, nullable=False)
    language = Column(String(8), nullable=False, default="en")
    emotion = Column(String(32), nullable=True)
    citations_json = Column(Text, nullable=False, default="[]")
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class SyncRunModel(Base):
    """One row per weekday/manual sync run, so status survives restarts and multiple instances."""

    __tablename__ = "sync_runs"

    id = Column(String(64), primary_key=True)
    ran_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)
    trigger = Column(String(32), nullable=False, default="manual")
    docs_checked = Column(Integer, nullable=False, default=0)
    docs_unchanged = Column(Integer, nullable=False, default=0)
    docs_fact_updated = Column(Integer, nullable=False, default=0)
    docs_failed = Column(Integer, nullable=False, default=0)
    docs_suspect = Column(Integer, nullable=False, default=0)


class WorkflowPackModel(Base):
    """Domain packs uploaded via the admin UI (override data/workflows/*.json with the same id)."""

    __tablename__ = "workflow_packs"

    workflow_id = Column(String(128), primary_key=True)
    domain = Column(String(128), nullable=False, index=True)
    pack_json = Column(Text, nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class AdminUserModel(Base):
    __tablename__ = "admin_users"

    email = Column(String(256), primary_key=True)
    password_hash = Column(String(512), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class CitizenUserModel(Base):
    """Public (citizen) accounts: lets a signed-in user keep their conversations across devices."""

    __tablename__ = "citizen_users"

    id = Column(String(64), primary_key=True)
    email = Column(String(256), nullable=False, unique=True, index=True)
    name = Column(String(256), nullable=False)
    password_hash = Column(String(512), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


def normalize_database_url(url: str) -> str:
    """Accept URLs as Neon/Supabase consoles print them (postgres:// or postgresql://).

    SQLAlchemy maps a bare postgresql:// to psycopg2, which we don't install; route to psycopg 3.
    """
    url = url.strip().strip('"').strip("'")
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def build_engine(database_url: str | None = None):
    url = normalize_database_url(database_url or os.getenv("DATABASE_URL", "sqlite:///./lanka_civic.db"))
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False}, future=True)
    # Neon's free tier suspends idle compute: ping pooled connections before use and recycle
    # them before the server-side idle timeout so the first request after a quiet spell works.
    return create_engine(url, future=True, pool_pre_ping=True, pool_recycle=300, pool_size=5, max_overflow=5)


engine = build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db(target_engine=None) -> None:
    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
