"""Multimodal attachment analyzer (Form B33, GN Report, CR2, Form B18, NIC) for auto-striking."""

import json
import os
from typing import List, Tuple

from pipeline.legacy_fonts import extract_pdf_three_branch

_DOC_RULES = [
    ("FORM_B33", ("b33", "b 33", "cause of death", "medical certificate")),
    ("FORM_B18", ("b18", "b 18", "inquirer", "coroner", "post-mortem", "jmo")),
    ("CR2", ("cr2", "cr 2", "declaration of death")),
    ("GN_REPORT", ("grama niladhari", "grama sevaka", "gn report", "gn_")),
    ("FORM_B63A", ("b63a", "certified copy")),
    ("NIC", ("national identity", "nic")),
]


def classify_and_extract_attachment(
    file_bytes: bytes, filename: str, content_type: str
) -> Tuple[str, str, List[str]]:
    """Classify uploaded citizen document and extract verification summary & missing fields."""
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your-gemini-api-key":
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            prompt = (
                "Inspect this Sri Lankan death-registration attachment. Classify detected_doc_type as one of: "
                "FORM_B33, GN_REPORT, CR2, FORM_B18, FORM_B63A, NIC, DEATH_CERTIFICATE, or UNKNOWN. "
                "Do NOT echo raw NIC numbers in extracted_summary. List any clearly missing fields or signatures.\n"
                'Return strict JSON: {"detected_doc_type": "...", "extracted_summary": "...", "missing_fields": ["..."]}'
            )
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=[
                    types.Part.from_bytes(data=file_bytes, mime_type=content_type or "application/octet-stream"),
                    prompt,
                ],
            )
            raw = (resp.text or "").strip().strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
            parsed = json.loads(raw)
            return (
                str(parsed.get("detected_doc_type", "UNKNOWN")),
                str(parsed.get("extracted_summary", f"Processed {filename}")),
                list(parsed.get("missing_fields", [])),
            )
        except Exception:
            pass

    # Deterministic fallback using PDF text + filename heuristics
    text_probe = filename.lower()
    if filename.lower().endswith(".pdf") or "pdf" in (content_type or "").lower():
        try:
            extracted = extract_pdf_three_branch(file_bytes)
            text_probe = f"{text_probe} {extracted.markdown_text.lower()}"
        except Exception:
            pass

    for doc_type, cues in _DOC_RULES:
        if any(c in text_probe for c in cues):
            return (
                doc_type,
                f"Identified {doc_type} from uploaded file '{filename}'.",
                [],
            )

    return ("UNKNOWN", f"Uploaded '{filename}', could not confirm form type automatically.", ["Verify document type"])
