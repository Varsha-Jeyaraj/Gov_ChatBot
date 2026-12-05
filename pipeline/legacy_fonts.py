"""Three-branch PDF triage router: Born-Digital UTF-8, Legacy Font Transcoding, and OCR."""

from dataclasses import dataclass
import os
import re
from typing import List, Optional

from pipeline.normalizer_text import normalize_unicode_nfc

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
        ocr_text = _ocr_with_document_ai(pdf_bytes)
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
            # Fallback to Document AI OCR on rendered PDF when glyph table cannot cleanly decode
            ocr_text = _ocr_with_document_ai(pdf_bytes)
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
