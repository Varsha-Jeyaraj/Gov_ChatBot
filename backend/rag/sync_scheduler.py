"""Weekday-only (Mon-Fri, skipping weekends) dynamic RAG watcher & Gemini Fact-Diff Judge."""

from dataclasses import dataclass
import logging
import os
from typing import Callable, List, Optional
import uuid

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy.orm import Session

from backend.rag.db import FactChangelogModel, SourceRecord, utc_now
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.ingestion_service import ingest_markdown_source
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


async def run_incremental_sync(
    db: Session,
    indexer: QdrantCloudIndexer,
    *,
    simulated_override: Optional[dict] = None,
) -> dict:
    """Check active URL sources and incrementally update Qdrant Cloud only when facts change."""
    sources: List[SourceRecord] = (
        db.query(SourceRecord).filter(SourceRecord.status == "active", SourceRecord.url.isnot(None)).all()
    )
    checked = 0
    unchanged = 0
    fact_updated = 0

    for src in sources:
        checked += 1
        if simulated_override and simulated_override.get("source_id") == src.id:
            new_md = simulated_override["new_markdown"]
            new_hash = compute_sha256(new_md)
            etag = "simulated"
            last_mod = utc_now().isoformat()
        else:
            try:
                fetched = await fetch_url_content(src.url, doc_type=src.doc_type)
            except Exception:
                continue
            new_md = fetched.markdown_text
            new_hash = fetched.clean_text_hash
            etag = fetched.etag
            last_mod = fetched.last_modified

        if src.clean_text_hash == new_hash:
            unchanged += 1
            src.last_crawled_at = utc_now()
            continue

        diff = judge_fact_change(src.last_markdown or "", new_md)
        if not diff.fact_changed:
            unchanged += 1
            src.clean_text_hash = new_hash
            src.etag = etag
            src.last_modified = last_mod
            src.last_markdown = new_md
            src.last_crawled_at = utc_now()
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
        fact_updated += 1

    db.commit()
    return {
        "docs_checked": checked,
        "docs_unchanged": unchanged,
        "docs_fact_updated": fact_updated,
        "ran_at": utc_now().isoformat(),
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
