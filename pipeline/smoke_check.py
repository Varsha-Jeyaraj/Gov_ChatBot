"""Backend A smoke check: Gemini, embeddings, Qdrant Cloud collections and the relational DB.

Usage:
  python -m pipeline.smoke_check                         # read-only connectivity checks
  python -m pipeline.smoke_check --recreate-collections  # DESTRUCTIVE: drop + recreate civic_* collections
"""

import pipeline.env  # noqa: F401  (must run before backend.rag.db reads DATABASE_URL)

import argparse
import os
import sys
import time


def _ok(label: str, detail: str = "") -> None:
    print(f"  [OK]   {label}{(' - ' + detail) if detail else ''}")


def _fail(label: str, exc: Exception) -> None:
    print(f"  [FAIL] {label} - {type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recreate-collections", action="store_true", help="drop and recreate civic_* collections")
    args = parser.parse_args()

    from backend.rag.gemini_client import gemini_backend, generate_json, is_gemini_configured
    from backend.rag.indexer import (
        QdrantCloudIndexer,
        create_qdrant_client,
        embed_dense,
        embedding_model_id,
    )

    failures = 0
    print(f"Gemini backend: {gemini_backend()}  |  embeddings: {embedding_model_id()}  |  "
          f"reranker: {os.getenv('RERANKER_BACKEND', 'gemini')}")

    print("\n1. Gemini")
    if not is_gemini_configured():
        print("  [SKIP] no Gemini credentials in .env")
    else:
        try:
            t0 = time.perf_counter()
            out = generate_json('Return {"pong": true}', model=os.getenv("GEMINI_RERANK_MODEL", "gemini-3.5-flash-lite"))
            _ok("generate_content", f"{out} in {time.perf_counter() - t0:.1f}s")
        except Exception as exc:
            failures += 1
            _fail("generate_content", exc)

    print("\n2. Embeddings")
    try:
        t0 = time.perf_counter()
        vecs = embed_dense(["මරණ සහතිකය ලබා ගන්නේ කෙසේද?", "இறப்புச் சான்றிதழ்", "death certificate"], task="query")
        _ok("embed_dense", f"{len(vecs)} x {len(vecs[0])}d in {time.perf_counter() - t0:.1f}s")
    except Exception as exc:
        failures += 1
        _fail("embed_dense", exc)

    print("\n3. Qdrant")
    try:
        client = create_qdrant_client()
        url = os.getenv("QDRANT_URL", "")
        where = url if url and "your-cluster-id" not in url else "in-memory (QDRANT_URL not set!)"
        if args.recreate_collections:
            confirm = input(f"Type RECREATE to drop all civic_* collections on {where}: ")
            if confirm.strip() != "RECREATE":
                print("  aborted")
                return 1
            QdrantCloudIndexer(client, check_embedding_model=False).recreate_collections()
            _ok("recreated collections")
        indexer = QdrantCloudIndexer(client)
        _ok("collections ready", f"{where} {indexer.collection_counts()}")
    except Exception as exc:
        failures += 1
        _fail("qdrant", exc)

    print("\n4. Relational DB")
    try:
        from sqlalchemy import text

        from backend.rag.db import SessionLocal, SourceRecord, engine, init_db

        init_db()
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
            n = db.query(SourceRecord).count()
        _ok("database", f"{engine.url.render_as_string(hide_password=True)} ({n} sources)")
    except Exception as exc:
        failures += 1
        _fail("database", exc)

    print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
