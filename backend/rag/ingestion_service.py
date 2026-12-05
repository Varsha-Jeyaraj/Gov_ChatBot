"""Unified dynamic ingestion service shared by seeding, Admin Portal, and Mon-Fri sync."""

from dataclasses import dataclass
from datetime import date
import hashlib
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from backend.rag.db import ParentSectionModel, SourceRecord, utc_now
from backend.rag.indexer import QdrantCloudIndexer
from pipeline.chunker import build_proxy_pointer_chunks
from pipeline.glossary_builder import extract_glossary_entries_from_text, merge_glossary_file
from pipeline.ingest import fetch_url_content
from pipeline.legacy_fonts import extract_pdf_three_branch
from pipeline.normalizer_text import compute_sha256

DEFAULT_GLOSSARY_PATH = Path("data/phonetic_aliases.json")


@dataclass
class IngestionResult:
    source_id: str
    collection_name: str
    chunks_indexed: int
    glossary_terms_added: int
    clean_text_hash: str


def ingest_markdown_source(
    db: Session,
    indexer: QdrantCloudIndexer,
    *,
    source_id: Optional[str] = None,
    url: Optional[str] = None,
    filename: Optional[str] = None,
    title: str,
    department: str,
    domain: str,
    language: str,
    doc_type: str,
    markdown_text: str,
    effective_from: Optional[str] = None,
    etag: Optional[str] = None,
    last_modified: Optional[str] = None,
    glossary_path: Path = DEFAULT_GLOSSARY_PATH,
    mark_prior_superseded: bool = True,
) -> IngestionResult:
    """Chunk Markdown, store parent sections, index into Qdrant Cloud, and enrich glossary."""
    today_iso = date.today().isoformat()
    eff_date = effective_from or today_iso
    sid = source_id or f"src_{hashlib.sha1((url or filename or title).encode('utf-8')).hexdigest()[:12]}"
    canonical_url = url or f"uploaded://{filename or sid}"
    clean_hash = compute_sha256(markdown_text)

    existing = db.query(SourceRecord).filter(SourceRecord.id == sid).first()
    if existing and mark_prior_superseded:
        indexer.mark_source_superseded(
            source_id=sid,
            language=existing.language,
            effective_to=today_iso,
            superseded_by=f"{sid}@{clean_hash[:8]}",
        )
        db.query(ParentSectionModel).filter(
            ParentSectionModel.source_id == sid,
            ParentSectionModel.status == "active",
        ).update({"status": "superseded", "effective_to": today_iso})

    parents, children = build_proxy_pointer_chunks(
        markdown_text,
        source_id=sid,
        title=title,
        department=department,
        domain=domain,
        language=language,
        source_url=canonical_url,
        effective_from=eff_date,
        status="active",
    )

    for parent in parents:
        # Include version suffix on updates so historical parent sections remain auditable
        versioned_node_id = f"{parent.node_id}_{clean_hash[:6]}"
        for child in children:
            if child.node_id == parent.node_id:
                child.node_id = versioned_node_id
                child.chunk_id = f"{versioned_node_id}_{child.chunk_id.split('_')[-1]}"

        db.merge(
            ParentSectionModel(
                node_id=versioned_node_id,
                source_id=sid,
                domain=domain,
                language=language,
                title=parent.title,
                breadcrumb=parent.breadcrumb,
                full_markdown=parent.full_markdown,
                source_url=canonical_url,
                effective_from=eff_date,
                status="active",
                page_no=parent.page_no,
            )
        )

    chunks_indexed = indexer.upsert_chunks(children)

    src_row = existing or SourceRecord(id=sid)
    src_row.url = url
    src_row.filename = filename
    src_row.title = title
    src_row.department = department
    src_row.domain = domain
    src_row.language = language
    src_row.doc_type = doc_type
    src_row.status = "active"
    src_row.effective_from = eff_date
    src_row.clean_text_hash = clean_hash
    src_row.etag = etag
    src_row.last_modified = last_modified
    src_row.last_markdown = markdown_text
    src_row.chunk_count = chunks_indexed
    src_row.last_crawled_at = utc_now()
    db.merge(src_row)
    db.commit()

    entries = extract_glossary_entries_from_text(markdown_text, domain=domain)
    glossary_added = merge_glossary_file(entries, glossary_path=glossary_path)

    from backend.rag.indexer import collection_for_language

    return IngestionResult(
        source_id=sid,
        collection_name=collection_for_language(language),
        chunks_indexed=chunks_indexed,
        glossary_terms_added=glossary_added,
        clean_text_hash=clean_hash,
    )


async def ingest_url_source(
    db: Session,
    indexer: QdrantCloudIndexer,
    *,
    url: str,
    title: str,
    department: str = "Government of Sri Lanka",
    domain: str = "general",
    language: str = "en",
    doc_type: str = "html",
    effective_from: Optional[str] = None,
    glossary_path: Path = DEFAULT_GLOSSARY_PATH,
) -> IngestionResult:
    """Fetch a URL and run unified ingestion into Qdrant Cloud + parent store."""
    fetched = await fetch_url_content(url, doc_type=doc_type)
    return ingest_markdown_source(
        db,
        indexer,
        url=url,
        title=title,
        department=department,
        domain=domain,
        language=language,
        doc_type=doc_type,
        markdown_text=fetched.markdown_text,
        effective_from=effective_from,
        etag=fetched.etag,
        last_modified=fetched.last_modified,
        glossary_path=glossary_path,
    )


def ingest_pdf_bytes_source(
    db: Session,
    indexer: QdrantCloudIndexer,
    *,
    pdf_bytes: bytes,
    filename: str,
    title: str,
    department: str = "Government of Sri Lanka",
    domain: str = "general",
    language: str = "en",
    effective_from: Optional[str] = None,
    glossary_path: Path = DEFAULT_GLOSSARY_PATH,
) -> IngestionResult:
    """Run 3-branch PDF triage (UTF-8 / legacy font / Document AI OCR) and index into Qdrant Cloud."""
    extracted = extract_pdf_three_branch(pdf_bytes)
    return ingest_markdown_source(
        db,
        indexer,
        filename=filename,
        title=title,
        department=department,
        domain=domain,
        language=language,
        doc_type="pdf",
        markdown_text=extracted.markdown_text,
        effective_from=effective_from,
        glossary_path=glossary_path,
    )
