"""URL / HTML / PDF fetcher with clean-Markdown extraction and content hash support."""

from dataclasses import dataclass
from typing import Optional

from bs4 import BeautifulSoup
import httpx

from pipeline.legacy_fonts import extract_pdf_three_branch
from pipeline.normalizer_text import compute_sha256, normalize_unicode_nfc


USER_AGENT = "LankaCivicRAG/1.0 (+civic information assistant; respects robots.txt)"


def ssl_verify_context():
    """Verify TLS with the OS trust store (truststore) when available.

    Several .gov.lk servers send an incomplete certificate chain. Browsers and the Windows/macOS
    trust stores fill in the missing intermediate; Python's bundled certifi store does not.
    This still fully verifies certificates - it only changes which trust store is used.
    """
    try:
        import ssl

        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return True


@dataclass
class FetchedContent:
    markdown_text: str
    clean_text_hash: str
    etag: Optional[str]
    last_modified: Optional[str]
    branch_used: str


def _table_to_markdown(table) -> str:
    """Render an HTML table (fee schedules, office lists) as a Markdown table, de-duplicating rows."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:  # nested tables are flattened into their cell
            continue
        cells = [
            normalize_unicode_nfc(c.get_text(" ", strip=True)).replace("|", "/")
            for c in tr.find_all(["th", "td"])
            if c.find_parent("tr") is tr
        ]
        if any(cells) and cells not in rows:
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    if width == 1:
        return "\n".join(f"- {r[0]}" for r in rows if r[0])
    out = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def html_to_clean_markdown(html: str) -> str:
    """Strip navbars, scripts, footers, and styles to isolate main government content."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    lines = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        # Each block is emitted once: skip anything nested in a table (rendered as a whole)
        # and paragraphs inside list items (already part of the item's text).
        if el.find_parent("table") is not None and el.name != "table":
            continue
        if el.name == "p" and el.find_parent("li") is not None:
            continue
        if el.name == "table":
            table_md = _table_to_markdown(el)
            if table_md:
                lines.append(table_md)
            continue
        text = normalize_unicode_nfc(el.get_text(" ", strip=True))
        if not text:
            continue
        if el.name == "h1":
            lines.append(f"# {text}")
        elif el.name == "h2":
            lines.append(f"## {text}")
        elif el.name in ("h3", "h4"):
            lines.append(f"### {text}")
        elif el.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)

    if not lines:
        return normalize_unicode_nfc(main.get_text("\n", strip=True))
    deduped = [ln for i, ln in enumerate(lines) if i == 0 or ln != lines[i - 1]]
    return "\n\n".join(deduped)


async def fetch_url_content(url: str, doc_type: str = "html", timeout_s: float = 25.0) -> FetchedContent:
    """Download an HTML page or PDF and return clean Markdown + SHA-256 hash."""
    async with httpx.AsyncClient(
        follow_redirects=True, timeout=timeout_s, verify=ssl_verify_context()
    ) as client:
        resp = await client.get(url, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()

    etag = resp.headers.get("etag")
    last_modified = resp.headers.get("last-modified")
    content_type = resp.headers.get("content-type", "").lower()

    if doc_type == "pdf" or "application/pdf" in content_type or url.lower().endswith(".pdf"):
        extracted = extract_pdf_three_branch(resp.content)
        md = extracted.markdown_text
        branch = extracted.branch_used
    else:
        md = html_to_clean_markdown(resp.text)
        branch = "html_main_content"

    return FetchedContent(
        markdown_text=md,
        clean_text_hash=compute_sha256(md),
        etag=etag,
        last_modified=last_modified,
        branch_used=branch,
    )
