"""AI-automated phonetic glossary extraction from newly ingested documents."""

import json
import os
from pathlib import Path
import re
from typing import Dict, List

_FORM_CODE_RE = re.compile(r"\b(?:Form\s+)?([A-Z]{1,3}\s?-?\d{1,3}[a-z]?)\b")


def extract_glossary_entries_from_text(text: str, domain: str) -> List[Dict]:
    """Use Gemini Flash when configured to extract Sri Lankan terms & phonetic variants.

    Falls back to deterministic form-code extraction when offline/testing without API keys.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your-gemini-api-key":
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = (
                "Extract key Sri Lankan government form codes, official titles, and services from the "
                "text below. Return ONLY valid JSON list of objects with keys: "
                "canonical_en, canonical_si, canonical_ta, variants (list of likely SinGlish, TanGlish, "
                "and speech-to-text pronunciation spellings).\n\n"
                f"Domain: {domain}\nText:\n{text[:4000]}"
            )
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=prompt,
            )
            raw = (resp.text or "").strip().strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict) and item.get("canonical_en")]
        except Exception:
            pass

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
