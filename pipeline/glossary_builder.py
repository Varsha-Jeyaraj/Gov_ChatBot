"""AI-automated phonetic glossary extraction from newly ingested documents."""

import json
import logging
import os
from pathlib import Path
import re
from typing import Dict, List

logger = logging.getLogger(__name__)

_FORM_CODE_RE = re.compile(r"\b(?:Form\s+)?([A-Z]{1,3}\s?-?\d{1,3}[a-z]?)\b")


def extract_glossary_entries_from_text(text: str, domain: str) -> List[Dict]:
    """Use Gemini Flash when configured to extract Sri Lankan terms & phonetic variants.

    Falls back to deterministic form-code extraction when offline/testing without API keys.
    """
    from backend.rag.gemini_client import generate_json, is_gemini_configured

    if is_gemini_configured():
        try:
            prompt = (
                "Extract the key Sri Lankan government form codes, official titles, offices and services "
                "from the text below, for a trilingual citizen assistant's phonetic glossary. For each, give "
                "canonical_en, canonical_si (Sinhala Unicode), canonical_ta (Tamil Unicode) and variants: "
                "likely SinGlish/TanGlish romanisations, common misspellings and speech-to-text spellings "
                "(lowercase). Only include terms actually present in the text; at most 15 entries.\n\n"
                f"Domain: {domain}\nText:\n{text[:8000]}"
            )
            parsed = generate_json(
                prompt,
                model=os.getenv("GEMINI_RERANK_MODEL", "gemini-3.5-flash-lite"),
                schema={
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "canonical_en": {"type": "STRING"},
                            "canonical_si": {"type": "STRING"},
                            "canonical_ta": {"type": "STRING"},
                            "variants": {"type": "ARRAY", "items": {"type": "STRING"}},
                        },
                        "required": ["canonical_en", "canonical_si", "canonical_ta", "variants"],
                    },
                },
            )
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict) and item.get("canonical_en")]
        except Exception as exc:
            logger.warning("Gemini glossary extraction failed, using regex fallback: %s", exc)

    # Deterministic fallback: extract form codes and generate spoken variants
    entries: List[Dict] = []
    seen = set()
    for match in _FORM_CODE_RE.finditer(text):
        code = match.group(1).replace(" ", "").upper()
        if code in seen or len(code) < 2:
            continue
        seen.add(code)
        entries.append(
            {
                "canonical_en": f"Form {code}",
                "canonical_si": f"පෝරමය {code}",
                "canonical_ta": f"படிவம் {code}",
                "variants": [code.lower(), f"form {code.lower()}", f"{code[0].lower()} {code[1:].lower()}"],
            }
        )
    return entries


def merge_glossary_file(new_entries: List[Dict], glossary_path: Path) -> int:
    """Merge newly extracted canonical terms & phonetic variants into phonetic_aliases.json."""
    if not new_entries:
        return 0

    if glossary_path.exists():
        data = json.loads(glossary_path.read_text(encoding="utf-8"))
    else:
        data = {"meta": {"generated_by": "pipeline/glossary_builder.py"}, "aliases": []}

    existing = {item["canonical_en"].lower(): item for item in data.get("aliases", [])}
    added = 0

    for entry in new_entries:
        key = entry["canonical_en"].lower()
        if key in existing:
            merged = set(existing[key].get("variants", [])) | set(entry.get("variants", []))
            existing[key]["variants"] = sorted(merged)
        else:
            existing[key] = entry
            added += 1

    data["aliases"] = list(existing.values())
    glossary_path.parent.mkdir(parents=True, exist_ok=True)
    glossary_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return added
