"""URL / HTML / PDF fetcher with clean-Markdown extraction and content hash support."""

from dataclasses import dataclass
from typing import Optional

from bs4 import BeautifulSoup
import httpx

from pipeline.legacy_fonts import extract_pdf_three_branch
from pipeline.normalizer_text import compute_sha256, normalize_unicode_nfc


@dataclass
class FetchedContent:
    markdown_text: str
    clean_text_hash: str
    etag: Optional[str]
    last_modified: Optional[str]
    branch_used: str


def html_to_clean_markdown(html: str) -> str:
    """Strip navbars, scripts, footers, and styles to isolate main government content."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    lines = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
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
    return "\n\n".join(lines)


async def fetch_url_content(url: str, doc_type: str = "html", timeout_s: float = 25.0) -> FetchedContent:
    """Download an HTML page or PDF and return clean Markdown + SHA-256 hash."""
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout_s) as client:
        resp = await client.get(url, headers={"User-Agent": "LankaCivicRAG/1.0"})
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
