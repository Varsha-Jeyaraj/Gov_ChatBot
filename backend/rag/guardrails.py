"""GOV.UK Chat-inspired pre-generation PII gate and post-generation URL allowlist."""

import re
from typing import Iterable, List, Tuple
from urllib.parse import urlparse

from sqlalchemy.orm import Session

from backend.rag.db import SourceRecord

# Sri Lankan NIC (9 digits + V/X or 12 digits), SL phone numbers, and email addresses
_SL_NIC_RE = re.compile(r"\b(?:\d{9}[vVxX]|\d{12})\b")
_SL_PHONE_RE = re.compile(r"(?:\+94|0)7\d(?:[\s-]?\d){7}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MARKDOWN_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")


def check_pre_gen_pii(text: str) -> Tuple[bool, List[str]]:
    """Detect Sri Lankan NIC numbers, phone numbers, or emails before LLM calls."""
    hits: List[str] = []
    if _SL_NIC_RE.search(text):
        hits.append("NIC")
    if _SL_PHONE_RE.search(text):
        hits.append("PHONE")
    if _EMAIL_RE.search(text):
        hits.append("EMAIL")
    return (len(hits) > 0, hits)


def redact_pii(text: str) -> str:
    """Mask PII spans for safe logging."""
    masked = _SL_NIC_RE.sub("[REDACTED_NIC]", text)
    masked = _SL_PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return _EMAIL_RE.sub("[REDACTED_EMAIL]", masked)


def get_canonical_url_allowlist(db: Session) -> set[str]:
    """Build dynamic URL allowlist from active (indexed) and reference (link-only) sources."""
    rows = (
        db.query(SourceRecord.url)
        .filter(SourceRecord.status.in_(("active", "reference")), SourceRecord.url.isnot(None))
        .all()
    )
    urls = set()
    for (url,) in rows:
        if url:
            urls.add(url.rstrip("/"))
            parsed = urlparse(url)
            if parsed.scheme and parsed.netloc:
                urls.add(f"{parsed.scheme}://{parsed.netloc}")
    return urls


def validate_output_urls(markdown_text: str, allowlist: Iterable[str]) -> Tuple[str, List[str]]:
    """Strip or neutralize any hyperlink not present in the canonical scraped allowlist."""
    allowed_set = {u.rstrip("/") for u in allowlist if u}
    allowed_hosts = {urlparse(u).netloc.lower() for u in allowed_set if urlparse(u).netloc}
    removed: List[str] = []

    def _replace(match: re.Match) -> str:
        raw_url = match.group(0).rstrip(".,;:")
        norm = raw_url.rstrip("/")
        host = urlparse(norm).netloc.lower()
        if norm in allowed_set or host in allowed_hosts:
            return match.group(0)
        removed.append(raw_url)
        return "[official portal link removed - unverified URL]"

    sanitized = _MARKDOWN_URL_RE.sub(_replace, markdown_text)
    return sanitized, removed
