"""CLI script to crawl and ingest all active sources from data/sources.csv into Qdrant Cloud."""

import pipeline.env  # noqa: F401  (load .env before backend.rag.db builds the engine)

import asyncio
import csv
from pathlib import Path

from backend.rag.db import SessionLocal, init_db
from backend.rag.indexer import QdrantCloudIndexer
from backend.rag.ingestion_service import ingest_url_source


async def seed_all(csv_path: Path = Path("data/sources.csv")) -> None:
    init_db()
    db = SessionLocal()
    indexer = QdrantCloudIndexer()

    try:
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("status", "active") != "active":
                    continue
                url = (row.get("url") or "").strip()
                if not url:
                    continue
                print(f"[SEED] Ingesting {row['id']}: {url} ({row['language']} -> civic_{row['language']})")
                try:
                    res = await ingest_url_source(
                        db,
                        indexer,
                        url=url,
                        title=row["title"],
                        department=row.get("department", "Government of Sri Lanka"),
                        domain=row.get("domain", "death_process"),
                        language=row.get("language", "en"),
                        doc_type=row.get("doc_type", "html"),
                        effective_from=row.get("effective_from") or None,
                    )
                    print(
                        f"  -> OK: {res.chunks_indexed} chunks in {res.collection_name}, "
                        f"+{res.glossary_terms_added} glossary terms"
                    )
                except Exception as exc:
                    print(f"  -> WARN: Failed to fetch {url}: {exc}")
    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(seed_all())
