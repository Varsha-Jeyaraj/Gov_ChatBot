"""Run the Fact-Diff sync once (locally, or as the Cloud Run Job behind Cloud Scheduler).

On Cloud Run the API scales to zero, so the in-process APScheduler cron can't be relied on.
Instead Cloud Scheduler starts this job Mon-Fri 02:00 Asia/Colombo (see docs/DEPLOY_CLOUD_RUN.md).

Usage:
  python -m pipeline.run_sync              # real run: re-index sources whose facts changed
  python -m pipeline.run_sync --dry-run    # fetch + judge only, write nothing
  python -m pipeline.run_sync --force-weekday   # run even on Sat/Sun (normally skipped)
"""

import pipeline.env  # noqa: F401  (load .env before backend.rag.db builds the engine)

import argparse
import asyncio
from datetime import datetime
import json
import os
import sys
from zoneinfo import ZoneInfo

from backend.rag.db import SessionLocal, SourceRecord, init_db
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.sync_scheduler import judge_fact_change, looks_broken, run_incremental_sync
from pipeline.ingest import fetch_url_content


async def dry_run() -> dict:
    db = SessionLocal()
    report = {"unchanged": 0, "noise": [], "fact_changed": [], "suspect": [], "failed": []}
    try:
        # Snapshot then release the connection: Neon drops connections idle inside a transaction
        sources = [
            (r.url, r.doc_type, r.clean_text_hash, r.last_markdown)
            for r in db.query(SourceRecord).filter(SourceRecord.status == "active", SourceRecord.url.isnot(None))
        ]
    finally:
        db.close()
    for url, doc_type, clean_hash, last_md in sources:
        try:
            fetched = await fetch_url_content(url, doc_type=doc_type)
        except Exception as exc:
            report["failed"].append({"url": url, "error": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        if fetched.clean_text_hash == clean_hash:
            report["unchanged"] += 1
        elif looks_broken(last_md or "", fetched.markdown_text):
            report["suspect"].append({"url": url, "chars": len(fetched.markdown_text)})
        else:
            diff = judge_fact_change(last_md or "", fetched.markdown_text)
            bucket = "fact_changed" if diff.fact_changed else "noise"
            report[bucket].append({"url": url, "summary": diff.summary})
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-weekday", action="store_true", help="also run on weekends")
    args = parser.parse_args()

    tz = ZoneInfo(os.getenv("APP_TIMEZONE", "Asia/Colombo"))
    if not args.force_weekday and datetime.now(tz).weekday() >= 5:
        print("Weekend in Asia/Colombo: sync skipped (use --force-weekday to override).")
        return 0

    init_db()
    if args.dry_run:
        report = asyncio.run(dry_run())
    else:
        db = SessionLocal()
        try:
            report = asyncio.run(run_incremental_sync(db, QdrantCloudIndexer(), trigger="cron-job"))
        finally:
            db.close()
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
