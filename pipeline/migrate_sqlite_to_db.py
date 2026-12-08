"""Copy the knowledge-base tables from a local SQLite file into DATABASE_URL (e.g. Neon Postgres).

Use when you seeded offline (or on a network that blocks Postgres port 5432) and need the shared
database to hold the Proxy-Pointer parent sections behind the vectors already in Qdrant Cloud.
Idempotent: rows are upserted by primary key, so re-running is safe.

Usage:
  python -m pipeline.migrate_sqlite_to_db                       # sources + active parent sections
  python -m pipeline.migrate_sqlite_to_db --sqlite ./lanka_civic.db --include-superseded
"""

import pipeline.env  # noqa: F401  (load .env before backend.rag.db builds the engine)

import argparse
import sys

from sqlalchemy.orm import sessionmaker

from backend.rag.db import ParentSectionModel, SessionLocal, SourceRecord, build_engine, engine, init_db


def _copy(src_db, dst_db, model, query_filter=None) -> int:
    query = src_db.query(model)
    if query_filter is not None:
        query = query.filter(query_filter)
    cols = [c.key for c in model.__table__.columns]
    n = 0
    for row in query.yield_per(200):
        dst_db.merge(model(**{c: getattr(row, c) for c in cols}))
        n += 1
        if n % 200 == 0:
            dst_db.flush()
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sqlite", default="./lanka_civic.db", help="source SQLite file")
    parser.add_argument("--include-superseded", action="store_true", help="also copy superseded parent sections")
    args = parser.parse_args()

    target = engine.url.render_as_string(hide_password=True)
    if engine.url.get_backend_name() == "sqlite":
        print(f"DATABASE_URL points at SQLite ({target}); set it to your Postgres URL first.")
        return 1

    src_engine = build_engine(f"sqlite:///{args.sqlite}")
    src_db = sessionmaker(bind=src_engine)()
    init_db()
    dst_db = SessionLocal()
    try:
        n_sources = _copy(src_db, dst_db, SourceRecord)
        parent_filter = None if args.include_superseded else (ParentSectionModel.status == "active")
        n_parents = _copy(src_db, dst_db, ParentSectionModel, parent_filter)
        dst_db.commit()
    except Exception:
        dst_db.rollback()
        raise
    finally:
        src_db.close()
        dst_db.close()

    print(f"Copied {n_sources} sources and {n_parents} parent sections from {args.sqlite} -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
