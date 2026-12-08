"""Proxy-Pointer structural Markdown chunker preserving unbroken parent sections."""

from dataclasses import dataclass, field
import hashlib
import re
from typing import List, Optional

from pipeline.normalizer_text import normalize_unicode_nfc

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


@dataclass
class ParentSectionRecord:
    node_id: str
    source_id: str
    domain: str
    language: str
    title: str
    breadcrumb: str
    full_markdown: str
    source_url: str
    effective_from: str
    status: str = "active"
    page_no: int = 1


@dataclass
class ChildChunkRecord:
    chunk_id: str
    node_id: str
    source_id: str
    domain: str
    language: str
    contextual_text: str
    raw_text: str
    breadcrumb: str
    source_url: str
    effective_from: str
    status: str = "active"
    page_no: int = 1
    metadata: dict = field(default_factory=dict)


# Progressively finer split points: paragraphs, lines, sentences (Latin, Sinhala kundaliya,
# Tamil/Latin full stops), then words. Pages whose text lives in <div>s arrive with only single
# newlines, so paragraph splitting alone would leave a 12k-char page as one oversized chunk.
_SPLIT_LEVELS = [
    re.compile(r"\n\s*\n"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?।෴])\s+"),
    re.compile(r"\s+"),
]


def _split_long_section(text: str, max_chars: int = 1400, _level: int = 0) -> List[str]:
    """Split oversized sections at the coarsest boundary that fits, never mid-word if avoidable."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    if _level >= len(_SPLIT_LEVELS):
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    joiner = "\n\n" if _level == 0 else ("\n" if _level == 1 else " ")
    pieces: List[str] = []
    for part in _SPLIT_LEVELS[_level].split(text):
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            pieces.extend(_split_long_section(part, max_chars, _level + 1))
        else:
            pieces.append(part)

    chunks: List[str] = []
    buf = ""
    for piece in pieces:
        candidate = f"{buf}{joiner}{piece}" if buf else piece
        if len(candidate) > max_chars and buf:
            chunks.append(buf)
            buf = piece
        else:
            buf = candidate
    if buf:
        chunks.append(buf)
    return chunks or [text]


def build_proxy_pointer_chunks(
    markdown_text: str,
    *,
    source_id: str,
    title: str,
    department: str,
    domain: str,
    language: str,
    source_url: str,
    effective_from: str,
    status: str = "active",
    max_chunk_chars: int = 1400,
) -> tuple[List[ParentSectionRecord], List[ChildChunkRecord]]:
    """Segment Markdown by structural headings and create Proxy-Pointer parent/child records."""
    lines = markdown_text.splitlines()
    sections: List[tuple[str, str]] = []
    heading_stack: List[tuple[int, str]] = []
    current_body: List[str] = []
    current_breadcrumb = f"{department} > {title}"

    for line in lines:
        match = _HEADING_RE.match(line.strip())
        if match:
            body_text = "\n".join(current_body).strip()
            if body_text:
                sections.append((current_breadcrumb, body_text))
                current_body = []

            level = len(match.group(1))
            heading_title = normalize_unicode_nfc(match.group(2))
            heading_stack = [(lvl, txt) for lvl, txt in heading_stack if lvl < level]
            heading_stack.append((level, heading_title))
            trail = " > ".join(txt for _, txt in heading_stack)
            current_breadcrumb = f"{department} > {title} > {trail}"
        else:
            current_body.append(line)

    tail_body = "\n".join(current_body).strip()
    if tail_body:
        sections.append((current_breadcrumb, tail_body))

    if not sections and markdown_text.strip():
        sections.append((current_breadcrumb, markdown_text.strip()))

    parents: List[ParentSectionRecord] = []
    children: List[ChildChunkRecord] = []

    for sec_idx, (breadcrumb, body) in enumerate(sections):
        clean_body = normalize_unicode_nfc(body)
        if not clean_body:
            continue

        node_seed = f"{source_id}:{sec_idx}:{breadcrumb}"
        node_id = hashlib.sha1(node_seed.encode("utf-8")).hexdigest()[:16]

        parents.append(
            ParentSectionRecord(
                node_id=node_id,
                source_id=source_id,
                domain=domain,
                language=language,
                title=title,
                breadcrumb=breadcrumb,
                full_markdown=clean_body,
                source_url=source_url,
                effective_from=effective_from,
                status=status,
            )
        )

        # Situational contextual header prepended before embedding & BM25 indexing
        situational_header = (
            f"[{breadcrumb} | Domain: {domain} | Lang: {language} | "
            f"Effective: {effective_from} | Status: {status}]"
        )
        for part_idx, part in enumerate(_split_long_section(clean_body, max_chars=max_chunk_chars)):
            chunk_id = f"{node_id}_{part_idx}"
            children.append(
                ChildChunkRecord(
                    chunk_id=chunk_id,
                    node_id=node_id,
                    source_id=source_id,
                    domain=domain,
                    language=language,
                    contextual_text=f"{situational_header}\n{part}",
                    raw_text=part,
                    breadcrumb=breadcrumb,
                    source_url=source_url,
                    effective_from=effective_from,
                    status=status,
                )
            )

    return parents, children
