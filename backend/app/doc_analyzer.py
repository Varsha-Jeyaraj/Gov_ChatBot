"""Multimodal attachment analyzer for auto-striking checklist steps.

Document types, recognition cues and missing-field checks come from the domain packs
(data/workflows/*.json or admin-uploaded), so new services need no code change here.
"""

import json
import re
from typing import List, Tuple

from backend.app.domain_registry import get_domain_registry
from backend.rag.guardrails import redact_pii
from pipeline.legacy_fonts import extract_pdf_three_branch
from backend.rag.gemini_client import default_model, get_genai_client, is_gemini_configured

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
    for pat, label in get_domain_registry().missing_field_rules(doc_type):
        if pat.search(text) and label not in missing:
            missing.append(label)
    return missing


def _known_doc_types() -> set:
    return {doc["doc_type"] for _pack, doc in get_domain_registry().document_specs()}


def _build_classification_prompt() -> str:
    specs = get_domain_registry().document_specs()
    type_lines = []
    check_lines = []
    for pack, doc in specs:
        label = doc.get("label") or doc["doc_type"]
        type_lines.append(f"- {doc['doc_type']}: {label} ({pack['workflow_title']})")
        for rule in doc.get("missing_field_rules", []):
            if rule["label"] not in check_lines:
                check_lines.append(rule["label"])
    checks = "; ".join(f"'{c}'" for c in check_lines) or "missing signatures, seals or dates"
    return (
        "Inspect this Sri Lankan government-service attachment. Classify detected_doc_type as exactly one of "
        "these codes, or UNKNOWN if none fits:\n" + "\n".join(type_lines) + "\n"
        "STRICT PRIVACY: NEVER echo raw Sri Lankan NIC numbers, phone numbers, or email addresses in "
        "extracted_summary or missing_fields. "
        f"Check carefully for incomplete sections, missing signatures, missing official seals or blank dates "
        f"(for example: {checks}) and list them clearly in missing_fields.\n"
        'Return strict JSON: {"detected_doc_type": "...", "extracted_summary": "...", "missing_fields": ["..."]}'
    )


def classify_and_extract_attachment(
    file_bytes: bytes, filename: str, content_type: str
) -> Tuple[str, str, List[str]]:
    """Classify uploaded citizen document and extract verification summary & missing fields."""
    mime_type = _infer_mime_type(filename, content_type)
    if is_gemini_configured() and file_bytes:
        try:
            from google.genai import types

            client = get_genai_client()
            prompt = _build_classification_prompt()
            if mime_type.startswith("text/"):
                text_content = file_bytes.decode("utf-8", errors="replace")[:12000]
                contents = [f"Filename: {filename}\n\nDocument Text:\n{text_content}\n\n{prompt}"]
            else:
                contents = [types.Part.from_bytes(data=file_bytes, mime_type=mime_type), prompt]

            resp = client.models.generate_content(
                model=default_model(),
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
            if doc_type not in _known_doc_types():
                doc_type = "UNKNOWN"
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

    doc_type = get_domain_registry().classify_document_text(text_probe)
    if doc_type:
        missing = _detect_missing_fields(doc_type, raw_text)
        summary = f"Identified {doc_type} from uploaded file '{filename}'."
        if missing:
            summary += f" Missing or incomplete items noted: {', '.join(missing)}."
        return doc_type, _sanitize_summary_text(summary), missing

    return ("UNKNOWN", f"Uploaded '{filename}', could not confirm form type automatically.", ["Verify document type"])
