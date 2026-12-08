"""Three-branch PDF triage router: Born-Digital UTF-8, Legacy Font Transcoding, and OCR."""

from dataclasses import dataclass
import logging
import os
import re
from typing import List, Optional

from pipeline.normalizer_text import normalize_unicode_nfc

logger = logging.getLogger(__name__)

LEGACY_FONT_SIGNATURES = (
    "fmabhaya",
    "fm_abhaya",
    "fm-abhaya",
    "dl-manel",
    "dlmanel",
    "kaputa",
    "thibus",
    "amalee",
    "bamini",
    "iskoola",
)

# Representative legacy ASCII-glyph transliteration hook (extendable with full UCSC LTRL tables).
_FM_ABHAYA_SAMPLE_MAP = {
    "uරණ": "මරණ",
    "iy;slh": "සහතිකය",
}

_SINHALA_TAMIL_RANGE_RE = re.compile(r"[\u0D80-\u0DFF\u0B80-\u0BFF]")
_MOJIBAKE_HINT_RE = re.compile(r"[ï¿½¤§¦±²³µ¶¸¹º»¼½¾¿]{2,}")


@dataclass
class ExtractedDocument:
    markdown_text: str
    branch_used: str  # "born_digital_utf8" | "legacy_font_transcode" | "scanned_ocr"
    page_count: int
    page_images_bytes: List[bytes]


def detect_legacy_font_names(font_names: List[str]) -> bool:
    """Return True if embedded PDF fonts match known legacy non-Unicode Sinhala/Tamil fonts."""
    lowered = " ".join(font_names).lower().replace(" ", "")
    return any(sig in lowered for sig in LEGACY_FONT_SIGNATURES)


def transcode_legacy_text(raw_text: str, font_names: List[str]) -> str:
    """Transcode legacy non-Unicode Sinhala/Tamil encodings toward Unicode NFC."""
    text = raw_text
    for legacy_seq, unicode_seq in _FM_ABHAYA_SAMPLE_MAP.items():
        text = text.replace(legacy_seq, unicode_seq)
    # Note: In production, wire full UCSC LTRL FM-Abhaya / Bamini lookup tables or route
    # heavily corrupted pages to OCR if unreadable glyphs persist.
    return normalize_unicode_nfc(text)


def _ocr_with_document_ai(pdf_bytes: bytes) -> Optional[str]:
    """Run Google Cloud Document AI OCR when GCP processor credentials are configured."""
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = os.getenv("DOCAI_LOCATION", "us")
    processor_id = os.getenv("DOCAI_PROCESSOR_ID")
    if not (project_id and processor_id):
        return None

    try:
        from google.cloud import documentai_v1 as documentai
    except ImportError:
        return None

    client = documentai.DocumentProcessorServiceClient()
    name = client.processor_path(project_id, location, processor_id)
    raw_document = documentai.RawDocument(content=pdf_bytes, mime_type="application/pdf")
    request = documentai.ProcessRequest(name=name, raw_document=raw_document)
    result = client.process_document(request=request)
    return normalize_unicode_nfc(result.document.text or "")


_GEMINI_OCR_PROMPT = (
    "Transcribe these pages of an official Sri Lankan government document into clean Markdown.\n"
    "- Output the text exactly as written, in its original script (Sinhala, Tamil, English) as "
    "proper Unicode. Do not translate, summarise or add commentary.\n"
    "- Use #/##/### for headings, '-' for bullets and Markdown tables for tables or forms "
    "(keep every fee, date, form code such as B33 / CR2, and cell value).\n"
    "- Skip page numbers, repeated headers/footers and stamps. Output only the Markdown."
)


def _ocr_with_gemini(pdf_bytes: bytes) -> Optional[str]:
    """OCR rendered PDF pages with Gemini vision (handles scans and legacy-font glyph soup)."""
    from backend.rag.gemini_client import generate_text, is_gemini_configured

    if not is_gemini_configured():
        return None

    import fitz  # PyMuPDF
    from google.genai import types

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    max_pages = int(os.getenv("OCR_MAX_PAGES", "40"))
    pages_per_call = 6
    model = os.getenv("GEMINI_OCR_MODEL", "gemini-3.5-flash")
    parts_out: List[str] = []
    for start in range(0, min(len(doc), max_pages), pages_per_call):
        stop = min(start + pages_per_call, len(doc), max_pages)
        contents: list = [
            types.Part.from_bytes(data=doc[i].get_pixmap(dpi=150).tobytes("png"), mime_type="image/png")
            for i in range(start, stop)
        ]
        contents.append(_GEMINI_OCR_PROMPT)
        text = generate_text(contents, model=model).strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("markdown").strip()
        parts_out.append(text)
    merged = "\n\n".join(p for p in parts_out if p)
    return normalize_unicode_nfc(merged) if merged else None


def _ocr_pdf(pdf_bytes: bytes) -> Optional[str]:
    """OCR router: OCR_BACKEND=gemini (default) tries Gemini then Document AI; 'docai' the reverse."""
    order = ["gemini", "docai"]
    if os.getenv("OCR_BACKEND", "gemini").lower() == "docai":
        order.reverse()
    for backend in order:
        try:
            text = _ocr_with_gemini(pdf_bytes) if backend == "gemini" else _ocr_with_document_ai(pdf_bytes)
        except Exception as exc:
            logger.warning("OCR backend %s failed: %s", backend, exc)
            continue
        if text and text.strip():
            return text
    return None


def extract_pdf_three_branch(pdf_bytes: bytes) -> ExtractedDocument:
    """Extract Markdown text from PDF using the 3-branch Sri Lankan triage router."""
    import fitz  # PyMuPDF

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_texts: List[str] = []
    font_names: List[str] = []
    page_images: List[bytes] = []

    for idx, page in enumerate(doc):
        page_texts.append(page.get_text("text") or "")
        for font in page.get_fonts(full=True):
            if len(font) > 3 and font[3]:
                font_names.append(str(font[3]))
        if idx < 10:  # Preserve page PNGs for complex table/form visual grounding
            pix = page.get_pixmap(dpi=144)
            page_images.append(pix.tobytes("png"))

    joined = "\n\n".join(page_texts).strip()
    page_count = len(doc)

    # Branch 3: Scanned / image-only PDF (or mojibake)
    if len(joined) < 40 or _MOJIBAKE_HINT_RE.search(joined):
        ocr_text = _ocr_pdf(pdf_bytes)
        return ExtractedDocument(
            markdown_text=ocr_text or normalize_unicode_nfc(joined),
            branch_used="scanned_ocr",
            page_count=page_count,
            page_images_bytes=page_images,
        )

    # Branch 2: Legacy non-Unicode font detected without valid Sinhala/Tamil Unicode
    if detect_legacy_font_names(font_names) and not _SINHALA_TAMIL_RANGE_RE.search(joined):
        transcoded = transcode_legacy_text(joined, font_names)
        if not _SINHALA_TAMIL_RANGE_RE.search(transcoded):
            # Fallback to Gemini / Document AI OCR on rendered pages when glyph table cannot cleanly decode
            ocr_text = _ocr_pdf(pdf_bytes)
            if ocr_text:
                return ExtractedDocument(
                    markdown_text=ocr_text,
                    branch_used="scanned_ocr",
                    page_count=page_count,
                    page_images_bytes=page_images,
                )
        return ExtractedDocument(
            markdown_text=transcoded,
            branch_used="legacy_font_transcode",
            page_count=page_count,
            page_images_bytes=page_images,
        )

    # Branch 1: Born-digital valid UTF-8
    return ExtractedDocument(
        markdown_text=normalize_unicode_nfc(joined),
        branch_used="born_digital_utf8",
        page_count=page_count,
        page_images_bytes=page_images,
    )
