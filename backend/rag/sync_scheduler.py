"""Weekday-only (Mon-Fri, skipping weekends) dynamic RAG watcher & Gemini Fact-Diff Judge."""

from dataclasses import dataclass
from types import SimpleNamespace
import logging
import os
from typing import Callable, List, Optional
import uuid

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy.orm import Session

from backend.rag.db import FactChangelogModel, SourceRecord, SyncRunModel, utc_now
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.ingestion_service import MIN_CONTENT_CHARS, ingest_markdown_source, visible_text_chars
from pipeline.ingest import fetch_url_content
from pipeline.normalizer_text import compute_sha256

logger = logging.getLogger(__name__)


@dataclass
class FactDiffOutcome:
    fact_changed: bool
    summary: str


def judge_fact_change(old_markdown: str, new_markdown: str) -> FactDiffOutcome:
    """Determine if civic facts (fees, deadlines, forms, steps) changed vs. layout/typo tweaks."""
    if compute_sha256(old_markdown) == compute_sha256(new_markdown):
        return FactDiffOutcome(fact_changed=False, summary="No text change")

    from backend.rag.gemini_client import generate_json, is_gemini_configured

    if is_gemini_configured():
        try:
            prompt = (
                "You audit official Sri Lankan government guidance pages for a citizen assistant.\n"
                "Compare OLD vs NEW text. Set fact_changed=true ONLY if a citizen-relevant fact changed: "
                "fees/fines, deadlines/processing times, required forms or documents, procedural steps, "
                "eligibility, offices/contacts, or effective dates. Banners, news tickers, menus, "
                "visitor counters, dates of 'last updated', reordering, formatting and typo fixes are NOT "
                "fact changes. The text may be English, Sinhala or Tamil.\n"
                "summary: one concise English sentence naming the changed fact(s) with old -> new values, "
                "or why it is noise.\n\n"
                f"OLD:\n{old_markdown[:12000]}\n\nNEW:\n{new_markdown[:12000]}"
            )
            parsed = generate_json(
                prompt,
                schema={
                    "type": "OBJECT",
                    "properties": {
                        "fact_changed": {"type": "BOOLEAN"},
                        "summary": {"type": "STRING"},
                    },
                    "required": ["fact_changed", "summary"],
                },
            )
            return FactDiffOutcome(
                fact_changed=bool(parsed.get("fact_changed", False)),
                summary=str(parsed.get("summary", "Content updated")),
            )
        except Exception as exc:
            logger.warning("Gemini fact-diff judge failed, using regex fallback: %s", exc)

    # Deterministic fallback: detect numeric/fee/deadline/form diffs
    import re

    num_re = re.compile(r"(?:Rs\.?\s*\d+|\b\d+\s*(?:days?|months?|years?)\b|Form\s+[A-Z0-9]+)", re.I)
    old_facts = set(num_re.findall(old_markdown))
    new_facts = set(num_re.findall(new_markdown))
    if old_facts != new_facts:
        added = sorted(new_facts - old_facts)
        removed = sorted(old_facts - new_facts)
        return FactDiffOutcome(
            fact_changed=True,
            summary=f"Rule facts updated (removed: {removed or 'none'}; added: {added or 'none'})",
        )
    return FactDiffOutcome(fact_changed=False, summary="Layout or non-factual text tweak")


_SOURCE_FIELDS = ("id", "url", "title", "department", "domain", "language", "doc_type", "clean_text_hash", "last_markdown")
SUSPECT_SHRINK_RATIO = float(os.getenv("SYNC_SUSPECT_SHRINK_RATIO", "0.4"))


def looks_broken(old_markdown: str, new_markdown: str) -> bool:
    """True if a fetched page looks like an outage/error shell rather than a real revision.

    A page that collapses to a splash/"Loading" shell, or loses most of its text at once, is far
    more likely a broken portal than a rewritten rule. Re-indexing it would supersede good
    guidance with junk, so the sync keeps the old version and re-checks on the next run.
    """
    new_len = visible_text_chars(new_markdown)
    old_len = visible_text_chars(old_markdown or "")
    if new_len < MIN_CONTENT_CHARS:
        return True
    return old_len > 0 and new_len < SUSPECT_SHRINK_RATIO * old_len


async def run_incremental_sync(
    db: Session,
    indexer: QdrantCloudIndexer,
    *,
    simulated_override: Optional[dict] = None,
    trigger: str = "manual",
) -> dict:
    """Check active URL sources and incrementally update Qdrant Cloud only when facts change."""
    # Snapshot sources, then end the transaction: fetching ~50 portals and calling Gemini takes
    # minutes, and Neon terminates connections left idle inside an open transaction. All slow
    # network work happens outside a transaction; each write is a short transaction of its own.
    sources: List[SimpleNamespace] = [
        SimpleNamespace(**{c: getattr(row, c) for c in _SOURCE_FIELDS})
        for row in db.query(SourceRecord).filter(SourceRecord.status == "active", SourceRecord.url.isnot(None))
    ]
    db.commit()
    checked = unchanged = fact_updated = failed = suspect = 0
    changes: List[dict] = []

    def _save(source_id: str, **fields) -> None:
        row = db.get(SourceRecord, source_id)
        for key, value in fields.items():
            setattr(row, key, value)
        db.commit()

    for src in sources:
        checked += 1
        simulated = bool(simulated_override and simulated_override.get("source_id") == src.id)
        try:
            if simulated:
                new_md = simulated_override["new_markdown"]
                new_hash = compute_sha256(new_md)
                etag = "simulated"
                last_mod = utc_now().isoformat()
            else:
                fetched = await fetch_url_content(src.url, doc_type=src.doc_type)
                new_md = fetched.markdown_text
                new_hash = fetched.clean_text_hash
                etag = fetched.etag
                last_mod = fetched.last_modified

            if src.clean_text_hash == new_hash:
                unchanged += 1
                _save(src.id, last_crawled_at=utc_now())
                continue

            if not simulated and looks_broken(src.last_markdown or "", new_md):
                suspect += 1
                logger.warning(
                    "Sync: %s looks broken (%d -> %d visible chars); keeping previous version",
                    src.url, visible_text_chars(src.last_markdown or ""), visible_text_chars(new_md),
                )
                continue

            diff = judge_fact_change(src.last_markdown or "", new_md)
            if not diff.fact_changed:
                unchanged += 1
                _save(
                    src.id,
                    clean_text_hash=new_hash,
                    etag=etag,
                    last_modified=last_mod,
                    last_markdown=new_md,
                    last_crawled_at=utc_now(),
                )
                continue

            ingest_markdown_source(
                db,
                indexer,
                source_id=src.id,
                url=src.url,
                title=src.title,
                department=src.department,
                domain=src.domain,
                language=src.language,
                doc_type=src.doc_type,
                markdown_text=new_md,
                etag=etag,
                last_modified=last_mod,
                mark_prior_superseded=True,
            )
            db.add(
                FactChangelogModel(
                    id=f"chg_{uuid.uuid4().hex[:10]}",
                    source_id=src.id,
                    domain=src.domain,
                    summary=diff.summary,
                    old_version_status="superseded",
                )
            )
            db.commit()
            fact_updated += 1
            changes.append({"source_id": src.id, "url": src.url, "summary": diff.summary})
        except Exception as exc:  # one broken portal must not abort the whole weekday run
            db.rollback()
            failed += 1
            logger.warning("Sync: %s failed: %s: %s", src.url, type(exc).__name__, exc)

    ran_at = utc_now()
    run = SyncRunModel(
        id=f"run_{uuid.uuid4().hex[:10]}",
        ran_at=ran_at,
        trigger=trigger,
        docs_checked=checked,
        docs_unchanged=unchanged,
        docs_fact_updated=fact_updated,
        docs_failed=failed,
        docs_suspect=suspect,
    )
    db.add(run)
    db.commit()
    return {
        "run_id": run.id,
        "docs_checked": checked,
        "docs_unchanged": unchanged,
        "docs_fact_updated": fact_updated,
        "docs_failed": failed,
        "docs_suspect_skipped": suspect,
        "changes": changes,
        "ran_at": ran_at.isoformat(),
    }


def build_weekday_cron_trigger(
    hour: int = 2, minute: int = 0, tz: str = "Asia/Colombo"
) -> CronTrigger:
    """Create APScheduler trigger running Monday-Friday only (weekends explicitly skipped)."""
    return CronTrigger(day_of_week="mon-fri", hour=hour, minute=minute, timezone=tz)


def start_weekday_scheduler(job_fn: Callable) -> BackgroundScheduler:
    """Start the background weekday-only sync scheduler."""
    tz = os.getenv("APP_TIMEZONE", "Asia/Colombo")
    hour = int(os.getenv("SYNC_CRON_HOUR", "2"))
    minute = int(os.getenv("SYNC_CRON_MINUTE", "0"))
    scheduler = BackgroundScheduler(timezone=tz)
    scheduler.add_job(
        job_fn,
        trigger=build_weekday_cron_trigger(hour=hour, minute=minute, tz=tz),
        id="weekday_civic_rag_sync",
        replace_existing=True,
    )
    scheduler.start()
    return scheduler
