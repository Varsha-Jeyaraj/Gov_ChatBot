"""Multimodal attachment analyzer (Form B33, GN Report, CR2, Form B18, NIC) for auto-striking."""

import json
import os
import re
from typing import List, Tuple

from backend.rag.guardrails import redact_pii
from pipeline.legacy_fonts import extract_pdf_three_branch

_DOC_RULES = [
    ("FORM_B33", ("b33", "b 33", "b-33", "cause of death", "medical certificate", "මරණයට හේතුව", "மரண காரண")),
    ("FORM_B18", ("b18", "b 18", "b-18", "inquirer", "coroner", "post-mortem", "post mortem", "jmo", "හදිසි මරණ", "திடீர் மரண")),
    ("CR2", ("cr2", "cr 2", "cr-2", "cr02", "declaration of death", "මරණ ප්‍රකාශය", "இறப்பு அறிவிப்பு")),
    ("GN_REPORT", ("grama niladhari", "grama sevaka", "grama sewaka", "gn report", "gn_", "ග්‍රාම නිලධාරී", "கிராம சேவகர்")),
    ("FORM_B63A", ("b63a", "b63 a", "b-63a", "certified copy")),
    ("DEATH_CERTIFICATE", ("certificate of death", "death certificate", "මරණ සහතිකය", "இறப்புச் சான்றிதழ்")),
    ("NIC", ("national identity", "nic", "ජාතික හැඳුනුම්පත", "தேசிய அடையாள")),
]

_MISSING_FIELD_RULES: dict[str, List[tuple[re.Pattern, str]]] = {
    "FORM_B33": [
        (re.compile(r"(?:medical\s+officer\s+signature|doctor\s+signature|signature)\s*[:\-]?\s*(?:_+|\[\s*missing\s*\]|missing|blank|none|n/a|not\s+signed|$)", re.I | re.M), "Medical Officer signature missing"),
        (re.compile(r"(?:unsigned|no\s+medical\s+officer\s+signature|signature\s+missing)", re.I), "Medical Officer signature missing"),
        (re.compile(r"cause\s+of\s+death\s*[:\-]?\s*(?:_+|\[\s*missing\s*\]|missing|blank|unknown|$)", re.I | re.M), "Cause of death section incomplete"),
        (re.compile(r"(?:hospital\s+stamp|official\s+seal)\s*[:\-]?\s*(?:missing|blank|none|absent)", re.I), "Hospital official stamp/seal missing"),
    ],
    "GN_REPORT": [
        (re.compile(r"(?:gn\s+signature|grama\s+niladhari\s+signature|signature)\s*[:\-]?\s*(?:_+|\[\s*missing\s*\]|missing|blank|none|not\s+signed|$)", re.I | re.M), "Grama Niladhari signature missing"),
        (re.compile(r"(?:unsigned|signature\s+missing|seal\s+missing)", re.I), "Grama Niladhari signature or official seal missing"),
        (re.compile(r"(?:gn\s+division|division)\s*[:\-]?\s*(?:_+|\[\s*missing\s*\]|missing|blank|$)", re.I | re.M), "GN Division name/number missing"),
    ],
    "CR2": [
        (re.compile(r"(?:informant\s+signature|signature)\s*[:\-]?\s*(?:_+|\[\s*missing\s*\]|missing|blank|none|not\s+signed|$)", re.I | re.M), "Informant signature missing"),
        (re.compile(r"(?:unsigned|signature\s+missing)", re.I), "Informant or Registrar signature missing"),
        (re.compile(r"date\s+of\s+death\s*[:\-]?\s*(?:_+|\[\s*missing\s*\]|missing|blank|$)", re.I | re.M), "Date of death missing"),
    ],
    "FORM_B18": [
        (re.compile(r"(?:inquirer\s+signature|magistrate\s+signature|signature)\s*[:\-]?\s*(?:_+|\[\s*missing\s*\]|missing|blank|none|not\s+signed|$)", re.I | re.M), "Inquirer into Sudden Deaths signature missing"),
        (re.compile(r"(?:unsigned|signature\s+missing)", re.I), "Inquirer into Sudden Deaths signature missing"),
        (re.compile(r"(?:verdict|finding|cause\s+of\s+death)\s*[:\-]?\s*(?:_+|\[\s*missing\s*\]|missing|blank|$)", re.I | re.M), "Inquest finding / cause of death missing"),
    ],
}

_EXT_TO_MIME = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


def _infer_mime_type(filename: str, content_type: str) -> str:
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct and ct != "application/octet-stream":
        return ct
    lower = (filename or "").lower()
    for ext, mime in _EXT_TO_MIME.items():
        if lower.endswith(ext):
            return mime
    return "application/octet-stream"


def _sanitize_summary_text(text: str) -> str:
    """Ensure raw Sri Lankan NICs, phone numbers, and emails never appear in extracted summaries."""
    cleaned = redact_pii(text or "")
    # Also redact Sri Lankan landline numbers like 011-2345678 or +94 11 234 5678
    cleaned = re.sub(r"(?:\+94[\s-]?|0)\d{2}[\s-]?\d{3}[\s-]?\d{4}\b", "[REDACTED_PHONE]", cleaned)
    return cleaned


def _detect_missing_fields(doc_type: str, text: str) -> List[str]:
    missing: List[str] = []
    for pat, label in _MISSING_FIELD_RULES.get(doc_type, []):
        if pat.search(text) and label not in missing:
            missing.append(label)
    return missing


def classify_and_extract_attachment(
    file_bytes: bytes, filename: str, content_type: str
) -> Tuple[str, str, List[str]]:
    """Classify uploaded citizen document and extract verification summary & missing fields."""
    mime_type = _infer_mime_type(filename, content_type)
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your-gemini-api-key" and file_bytes:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            prompt = (
                "Inspect this Sri Lankan death-registration attachment. Classify detected_doc_type as one of: "
                "FORM_B33, GN_REPORT, CR2, FORM_B18, FORM_B63A, NIC, DEATH_CERTIFICATE, or UNKNOWN. "
                "STRICT PRIVACY: NEVER echo raw Sri Lankan NIC numbers, phone numbers, or email addresses in "
                "extracted_summary or missing_fields. "
                "Check carefully for incomplete sections, missing signatures (e.g. 'Medical Officer signature missing', "
                "'Grama Niladhari signature missing', 'Informant signature missing', 'Inquirer signature missing'), "
                "missing official seals, or blank dates and list them clearly in missing_fields.\n"
                'Return strict JSON: {"detected_doc_type": "...", "extracted_summary": "...", "missing_fields": ["..."]}'
            )
            if mime_type.startswith("text/"):
                text_content = file_bytes.decode("utf-8", errors="replace")[:12000]
                contents = [f"Filename: {filename}\n\nDocument Text:\n{text_content}\n\n{prompt}"]
            else:
                contents = [types.Part.from_bytes(data=file_bytes, mime_type=mime_type), prompt]

            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw = (resp.text or "").strip().strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
            parsed = json.loads(raw)
            doc_type = str(parsed.get("detected_doc_type", "UNKNOWN")).upper()
            summary = _sanitize_summary_text(str(parsed.get("extracted_summary", f"Processed {filename}")))
            missing = [_sanitize_summary_text(str(m)) for m in parsed.get("missing_fields", []) if str(m).strip()]
            return doc_type, summary, missing
        except Exception:
            pass

    # Deterministic fallback using PDF text, plain text, and filename heuristics
    raw_text = ""
    if mime_type == "application/pdf" or filename.lower().endswith(".pdf"):
        try:
            extracted = extract_pdf_three_branch(file_bytes)
            raw_text = extracted.markdown_text
        except Exception:
            raw_text = ""
    elif mime_type.startswith("text/") or filename.lower().endswith((".txt", ".md", ".csv")):
        raw_text = file_bytes.decode("utf-8", errors="replace")

    text_probe = f"{filename.lower()} {raw_text.lower()}".strip()

    for doc_type, cues in _DOC_RULES:
        if any(c in text_probe for c in cues):
            missing = _detect_missing_fields(doc_type, raw_text)
            summary = f"Identified {doc_type} from uploaded file '{filename}'."
            if missing:
                summary += f" Missing or incomplete items noted: {', '.join(missing)}."
            return doc_type, _sanitize_summary_text(summary), missing

    return ("UNKNOWN", f"Uploaded '{filename}', could not confirm form type automatically.", ["Verify document type"])
