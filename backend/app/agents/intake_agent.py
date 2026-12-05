"""Sub-Agent 1: Pre-Gen PII Gate, Pronunciation/SinGlish Normalizer, and Emotion Classifier."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Dict, List, Literal, Optional

from backend.app.schemas import EmotionType, NormalizedQueries
from backend.rag.guardrails import check_pre_gen_pii
from pipeline.normalizer_text import normalize_unicode_nfc

_SINHALA_CHAR_RE = re.compile(r"[\u0D80-\u0DFF]")
_TAMIL_CHAR_RE = re.compile(r"[\u0B80-\u0BFF]")
_SINGLISH_HINTS = ("gedara", "nathi", "una", "thaththa", "amma", "mokakda", "onada", "sahathik", "sevaka", "lagata", "ganna")
_TANGLISH_HINTS = ("irappu", "maranam", "veedu", "hospital la", "epdi", "pannanum", "vaanga")

_GRIEF_CUES = (
    "passed away", "died", "father died", "mother died", "lost my", "nathi una", "maruna",
    "මිය ගියා", "නැති වුණා", "இறந்து", "மரணம்", "sorry", "funeral", "burial", "cremation",
)
_URGENT_CUES = ("urgent", "immediately", "today", "tomorrow", "accident", "sudden", "police", "hadisi", "හදිසි", "திடீர்")
_CONFUSED_CUES = ("don't know", "confused", "which form", "how do i", "mokakda", "theriyala", "තේරෙන්නේ", "புரியவில்லை")


@dataclass
class IntakeAnalysis:
    pii_blocked: bool
    pii_types: List[str]
    detected_language: Literal["en", "si", "ta"]
    detected_emotion: EmotionType
    domain_hint: Optional[str]
    normalized_queries: NormalizedQueries


def load_phonetic_aliases(glossary_path: Path = Path("data/phonetic_aliases.json")) -> List[dict]:
    if not glossary_path.exists():
        return []
    data = json.loads(glossary_path.read_text(encoding="utf-8"))
    return data.get("aliases", [])


def detect_script_language(text: str, preferred: str = "auto") -> Literal["en", "si", "ta"]:
    if preferred in ("en", "si", "ta"):
        return preferred  # type: ignore[return-value]
    if _SINHALA_CHAR_RE.search(text):
        return "si"
    if _TAMIL_CHAR_RE.search(text):
        return "ta"
    lowered = text.lower()
    if any(tok in lowered for tok in _SINGLISH_HINTS):
        return "si"
    if any(tok in lowered for tok in _TANGLISH_HINTS):
        return "ta"
    return "en"


def classify_emotion(text: str) -> EmotionType:
    lowered = text.lower()
    if any(cue in lowered for cue in _GRIEF_CUES):
        return "grieving_distressed"
    if any(cue in lowered for cue in _URGENT_CUES):
        return "urgent_panicked"
    if any(cue in lowered for cue in _CONFUSED_CUES):
        return "confused_overwhelmed"
    return "calm_administrative"


def _apply_glossary_normalization(text: str, aliases: List[dict]) -> tuple[str, List[str], List[str], List[str]]:
    """Replace phonetic/SinGlish/STT variants with canonical EN/SI/TA terms."""
    lowered = text.lower()
    canonical_terms: List[str] = []
    en_extras: List[str] = []
    si_extras: List[str] = []
    ta_extras: List[str] = []

    for item in aliases:
        variants = item.get("variants", [])
        if any(v.lower() in lowered for v in variants) or item["canonical_en"].lower() in lowered:
            canonical_terms.append(item["canonical_en"])
            en_extras.append(item["canonical_en"])
            if item.get("canonical_si"):
                si_extras.append(item["canonical_si"])
            if item.get("canonical_ta"):
                ta_extras.append(item["canonical_ta"])

    return text, canonical_terms, en_extras, (si_extras + ta_extras)


def analyze_user_input(
    raw_text: str,
    *,
    preferred_language: str = "auto",
    glossary_path: Path = Path("data/phonetic_aliases.json"),
) -> IntakeAnalysis:
    """Run Sub-Agent 1: PII gate, phonetic normalization, 3-lang query expansion, and emotion detection."""
    cleaned = normalize_unicode_nfc(raw_text)
    pii_hit, pii_types = check_pre_gen_pii(cleaned)
    detected_lang = detect_script_language(cleaned, preferred_language)
    emotion = classify_emotion(cleaned)

    if pii_hit:
        return IntakeAnalysis(
            pii_blocked=True,
            pii_types=pii_types,
            detected_language=detected_lang,
            detected_emotion=emotion,
            domain_hint=None,
            normalized_queries=NormalizedQueries(canonical_terms=[], en=cleaned, si=cleaned, ta=cleaned),
        )

    aliases = load_phonetic_aliases(glossary_path)
    _, canonical_terms, en_extras, native_extras = _apply_glossary_normalization(cleaned, aliases)

    en_query = f"{cleaned} {' '.join(en_extras)}".strip()
    si_query = f"{cleaned} {' '.join(t for t in native_extras if _SINHALA_CHAR_RE.search(t))}".strip()
    ta_query = f"{cleaned} {' '.join(t for t in native_extras if _TAMIL_CHAR_RE.search(t))}".strip()

    # Optional Gemini Flash enhancement for complex SinGlish/TanGlish translation + emotion
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your-gemini-api-key":
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            glossary_hint = ", ".join(a["canonical_en"] for a in aliases[:20])
            prompt = (
                "Normalize this Sri Lankan citizen query (handle SinGlish, TanGlish, and speech "
                "mispronunciations using canonical terms like: "
                f"{glossary_hint}). Translate/expand into en, si, ta search queries WITHOUT "
                "inventing fees or form numbers. Also classify emotion as one of: "
                "grieving_distressed, urgent_panicked, confused_overwhelmed, calm_administrative.\n"
                'Return strict JSON: {"en": "...", "si": "...", "ta": "...", '
                '"canonical_terms": ["..."], "emotion": "..."}\n'
                f"Query: {cleaned}"
            )
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=prompt,
            )
            raw = (resp.text or "").strip().strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
            parsed = json.loads(raw)
            en_query = parsed.get("en") or en_query
            si_query = parsed.get("si") or si_query
            ta_query = parsed.get("ta") or ta_query
            canonical_terms = sorted(set(canonical_terms) | set(parsed.get("canonical_terms", [])))
            if parsed.get("emotion") in (
                "grieving_distressed",
                "urgent_panicked",
                "confused_overwhelmed",
                "calm_administrative",
            ):
                emotion = parsed["emotion"]
        except Exception:
            pass

    lowered = en_query.lower()
    death_markers = ("death", "died", "b33", "cr2", "b18", "grama niladhari", "marana", "irappu")
    domain_hint = "death_process" if any(m in lowered for m in death_markers) else None

    return IntakeAnalysis(
        pii_blocked=False,
        pii_types=[],
        detected_language=detected_lang,
        detected_emotion=emotion,
        domain_hint=domain_hint,
        normalized_queries=NormalizedQueries(
            canonical_terms=canonical_terms,
            en=en_query,
            si=si_query,
            ta=ta_query,
        ),
    )
