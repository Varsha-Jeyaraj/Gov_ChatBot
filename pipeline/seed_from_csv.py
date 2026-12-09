"""CLI script to crawl and ingest all sources from data/sources.csv into Qdrant Cloud.

status column:
  active    -> fetch (HTML or PDF), chunk, embed and index; watched by the Mon-Fri sync
  reference -> register the URL for the citation allowlist only (homepages, JS apps); not indexed
  anything else (inactive, retired, ...) -> skipped

Unchanged pages (same clean-text hash as the stored copy) are skipped, so re-running is cheap.

Usage:
  python -m pipeline.seed_from_csv               # seed everything
  python -m pipeline.seed_from_csv --only RGD-01 PEN-03
  python -m pipeline.seed_from_csv --force       # re-embed even when unchanged
"""

import pipeline.env  # noqa: F401  (load .env before backend.rag.db builds the engine)

import argparse
import asyncio
import csv
from pathlib import Path
from typing import List, Optional

from backend.rag.db import SessionLocal, SourceRecord, init_db
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.ingestion_service import (
    MIN_CONTENT_CHARS,
    ingest_markdown_source,
    register_reference_source,
    source_id_for,
)
from pipeline.ingest import fetch_url_content


async def seed_all(
    csv_path: Path = Path("data/sources.csv"),
    only: Optional[List[str]] = None,
    force: bool = False,
) -> None:
    init_db()
    db = SessionLocal()
    indexer = QdrantCloudIndexer()
    stats = {"indexed": 0, "unchanged": 0, "thin": 0, "reference": 0, "failed": 0, "chunks": 0}

    try:
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if only and row["id"] not in only:
                continue
            url = (row.get("url") or "").strip()
            status = (row.get("status") or "active").strip().lower()
            if not url or status not in ("active", "reference"):
                continue
            meta = dict(
                title=row["title"],
                department=row.get("department") or "Government of Sri Lanka",
                domain=row.get("domain") or "general",
                language=row.get("language") or "en",
                doc_type=row.get("doc_type") or "html",
                effective_from=row.get("effective_from") or None,
            )

            if status == "reference":
                register_reference_source(db, indexer, url=url, **meta)
                stats["reference"] += 1
                print(f"[REF ] {row['id']}: {url} (allowlist only)")
                continue

            print(f"[SEED] {row['id']}: {url} ({meta['language']} -> civic_{meta['language']})")
            db.commit()  # never hold a transaction open across a slow fetch (Neon drops idle-in-tx)
            try:
                fetched = await fetch_url_content(url, doc_type=meta["doc_type"])
            except Exception as exc:
                stats["failed"] += 1
                print(f"  -> WARN: fetch failed: {type(exc).__name__}: {exc}")
                continue

            existing = db.query(SourceRecord).filter(SourceRecord.id == source_id_for(url)).first()
            if (
                not force
                and existing is not None
                and existing.status == "active"
                and existing.clean_text_hash == fetched.clean_text_hash
            ):
                stats["unchanged"] += 1
                print(f"  -> unchanged ({existing.chunk_count} chunks)")
                continue

            try:
                res = ingest_markdown_source(
                    db,
                    indexer,
                    url=url,
                    markdown_text=fetched.markdown_text,
                    etag=fetched.etag,
                    last_modified=fetched.last_modified,
                    min_content_chars=MIN_CONTENT_CHARS,
                    **meta,
                )
            except Exception as exc:
                db.rollback()
                stats["failed"] += 1
                print(f"  -> WARN: ingest failed: {type(exc).__name__}: {exc}")
                continue

            if res.chunks_indexed == 0:
                stats["thin"] += 1
                print(f"  -> THIN: {len(fetched.markdown_text)} chars via {fetched.branch_used}; registered, not indexed")
            else:
                stats["indexed"] += 1
                stats["chunks"] += res.chunks_indexed
                print(
                    f"  -> OK: {res.chunks_indexed} chunks ({fetched.branch_used}) in {res.collection_name}, "
                    f"+{res.glossary_terms_added} glossary terms"
                )
    finally:
        db.close()

    print(
        f"\nDone: {stats['indexed']} indexed ({stats['chunks']} chunks), {stats['unchanged']} unchanged, "
        f"{stats['thin']} thin, {stats['reference']} reference-only, {stats['failed']} failed"
    )
    print("Qdrant counts:", indexer.collection_counts())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default="data/sources.csv")
    parser.add_argument("--only", nargs="*", help="source ids to seed")
    parser.add_argument("--force", action="store_true", help="re-embed even if content is unchanged")
    args = parser.parse_args()
    asyncio.run(seed_all(Path(args.csv), only=set(args.only) if args.only else None, force=args.force))


if __name__ == "__main__":
    main()
