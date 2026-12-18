"""Sub-Agent 1: Pre-Gen PII Gate, Pronunciation/SinGlish Normalizer, and Emotion Classifier."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Dict, List, Literal, Optional, Sequence

from backend.app.domain_registry import count_hits, get_domain_registry
from backend.app.schemas import EmotionType, NormalizedQueries
from backend.rag.guardrails import check_pre_gen_pii
from pipeline.normalizer_text import normalize_unicode_nfc
from backend.rag.gemini_client import default_model, get_genai_client, is_gemini_configured

_SINHALA_CHAR_RE = re.compile(r"[\u0D80-\u0DFF]")
_TAMIL_CHAR_RE = re.compile(r"[\u0B80-\u0BFF]")
_SINGLISH_HINTS = (
    "gedara", "nathi", "una", "wuna", "thaththa", "taththa", "mokakda", "mokada",
    "monawada", "onada", "sahathik", "sevaka", "sewaka", "lagata", "ganna", "yanna",
    "denna", "karanna", "koheda", "kohetada", "keeyada", "eekata", "ekata", "maruna", "marana",
)
_TANGLISH_HINTS = (
    "irappu", "maranam", "veedu", "veetla", "hospital la", "epdi", "eppadi", "pannanum",
    "vaanga", "iranthu", "iranthutanga", "irandhutanga", "seththutanga", "enna", "venum",
    "athukku", "enga", "evvalavu", "evlo", "appa",
)

_GRIEF_CUES = (
    "passed away", "passed on", "died", "father died", "mother died", "lost my",
    "nathi una", "nathi wuna", "maruna", "miya giya", "මිය ගියා", "මියගියා",
    "නැති වුණා", "නැතිවුණා", "இறந்து", "மரணம்", "iranthutanga", "irandhutanga",
    "iranthuvittar", "irandhu", "seththutanga", "sorry", "funeral", "burial", "cremation",
)
_URGENT_CUES = (
    "urgent", "immediately", "today", "tomorrow", "accident", "sudden", "police",
    "hadisi", "හදිසි", "திடீர்", "avasaram", "அவசரம்",
)
_CONFUSED_CUES = (
    "don't know", "do not know", "don't understand", "confused", "which form", "what form",
    "which office", "how do i", "mokakda", "theriyala", "enna form", "mona form",
    "kohetada", "enga poganum", "තේරෙන්නේ", "புரியவில்லை",
)

_STT_CANONICAL_PATTERNS: List[tuple[re.Pattern, str, Optional[str], Optional[str]]] = [
    (re.compile(r"\b(?:bee|b)[\s-]*(?:thirty\s*three|33)\b", re.I), "Form B33", "පෝරමය B33", "படிவம் B33"),
    (re.compile(r"\b(?:see|c)[\s-]*(?:are|r)[\s-]*(?:two|2)\b", re.I), "Form CR2", "පෝරමය CR2", "படிவம் CR2"),
    (re.compile(r"\b(?:bee|b)[\s-]*(?:eighteen|18)\b", re.I), "Form B18", "පෝරමය B18", "படிவம் B18"),
    (re.compile(r"\b(?:bee|b)[\s-]*(?:sixty\s*three\s*a|63\s*a)\b", re.I), "Form B63a", "පෝරමය B63a", "படிவம் B63a"),
    (re.compile(r"\bgrama\s*se[vw]aka\b", re.I), "Grama Niladhari", "ග්‍රාම නිලධාරී", "கிராம சேவகர்"),
]

_FOLLOWUP_CUE_RE = re.compile(
    r"\b(?:that|it|this|those|they|there|same|fee\s+for|cost\s+of|how\s+much|"
    r"which\s+office|where\s+do\s+i|where\s+to|take\s+it|submit\s+it|next\s+step|"
    r"what\s+next|deadline\s+for|eekata|ekata|kohetada|keeyada|athukku|enga|evvalavu)\b",
    re.I,
)

# Cross-domain topic anchors carried across follow-up turns (never action/strike phrases).
# Domain-specific anchors come from each pack's "context_keywords".
_BASE_CONTEXT_KEYWORDS = (
    "grama niladhari", "divisional secretariat", "registrar",
    "passport", "passport renewal", "k-35a", "pension", "nic", "national identity card",
)


def _context_keywords() -> List[str]:
    out = list(_BASE_CONTEXT_KEYWORDS)
    for kw in get_domain_registry().context_keywords():
        if kw not in out:
            out.append(kw)
    return out


@dataclass
class IntakeAnalysis:
    pii_blocked: bool
    pii_types: List[str]
    detected_language: Literal["en", "si", "ta"]
    detected_emotion: EmotionType
    domain_hint: Optional[str]
    normalized_queries: NormalizedQueries
    current_turn_en: Optional[str] = None
    # One {en, si, ta, domain} search per separate need in the message (empty when there is only one)
    needs: List[Dict[str, Optional[str]]] = field(default_factory=list)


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
    si_score = sum(1 for tok in _SINGLISH_HINTS if tok in lowered)
    ta_score = sum(1 for tok in _TANGLISH_HINTS if tok in lowered)
    if si_score > ta_score:
        return "si"
    if ta_score > si_score:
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
    normalized_text = text
    canonical_terms: List[str] = []
    en_extras: List[str] = []
    si_extras: List[str] = []
    ta_extras: List[str] = []

    for pat, en_term, si_term, ta_term in _STT_CANONICAL_PATTERNS:
        if pat.search(normalized_text):
            normalized_text = pat.sub(en_term, normalized_text)
            canonical_terms.append(en_term)
            en_extras.append(en_term)
            if si_term:
                si_extras.append(si_term)
            if ta_term:
                ta_extras.append(ta_term)

    lowered = normalized_text.lower()
    for item in aliases:
        variants = item.get("variants", [])
        if any(v.lower() in lowered for v in variants) or item["canonical_en"].lower() in lowered:
            if item["canonical_en"] not in canonical_terms:
                canonical_terms.append(item["canonical_en"])
            if item["canonical_en"] not in en_extras:
                en_extras.append(item["canonical_en"])
            if item.get("canonical_si") and item["canonical_si"] not in si_extras:
                si_extras.append(item["canonical_si"])
            if item.get("canonical_ta") and item["canonical_ta"] not in ta_extras:
                ta_extras.append(item["canonical_ta"])

    return normalized_text, canonical_terms, en_extras, (si_extras + ta_extras)


def _is_followup_query(text: str) -> bool:
    """Detect whether a user message relies on prior turns (pronouns or short ellipsis)."""
    if _FOLLOWUP_CUE_RE.search(text):
        return True
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    lowered = text.lower()
    has_explicit_topic = get_domain_registry().detect_domain(lowered) is not None or count_hits(
        _context_keywords(), lowered
    ) > 0
    return len(words) <= 6 and not has_explicit_topic


def _valid_needs(raw: object) -> List[Dict[str, Optional[str]]]:
    """Clean Gemini's list of separate needs; a single need adds nothing over the main query."""
    out: List[Dict[str, Optional[str]]] = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and isinstance(item.get("en"), str) and item["en"].strip():
            need = {k: item[k] if isinstance(item.get(k), str) else item["en"] for k in ("en", "si", "ta")}
            domain = item.get("domain")
            known = isinstance(domain, str) and get_domain_registry().is_known_domain(domain)
            out.append({**need, "domain": domain if known else None})
    return out[:3] if len(out) > 1 else []


def _extract_history_context(
    conversation_history: Optional[Sequence[Dict[str, str]]],
    aliases: List[dict],
) -> tuple[List[str], Optional[str], List[str]]:
    """Extract safe topic anchors and domain hint from recent conversation turns."""
    if not conversation_history:
        return [], None, []

    recent = list(conversation_history)[-10:]
    topic_terms: List[str] = []
    history_canonical: List[str] = []
    domain_hint: Optional[str] = None
    registry = get_domain_registry()
    context_kws = _context_keywords()

    for msg in reversed(recent):
        content = normalize_unicode_nfc(msg.get("content", ""))
        if not content:
            continue
        lowered = content.lower()
        if domain_hint is None:
            domain_hint = registry.detect_domain(lowered)

        _, msg_canon, _, _ = _apply_glossary_normalization(content, aliases)
        for c in msg_canon:
            if c not in history_canonical:
                history_canonical.append(c)

        for kw in context_kws:
            if count_hits([kw], lowered) and kw not in topic_terms:
                topic_terms.append(kw)

        # Also extract title/noun tokens from recent user turns if no structured keyword matched
        if msg.get("role") == "user" and not topic_terms:
            for tok in re.findall(r"[A-Za-z0-9-]{4,}", content):
                tl = tok.lower()
                if tl not in {"what", "when", "where", "which", "that", "this", "with", "from", "have", "about", "please"}:
                    if tl not in topic_terms:
                        topic_terms.append(tok)
                    if len(topic_terms) >= 4:
                        break

    return topic_terms[:6], domain_hint, history_canonical[:6]


def _format_history_for_prompt(conversation_history: Optional[Sequence[Dict[str, str]]]) -> str:
    if not conversation_history:
        return "None"
    lines: List[str] = []
    for msg in list(conversation_history)[-10:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = normalize_unicode_nfc(msg.get("content", ""))[:400]
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "None"


def analyze_user_input(
    raw_text: str,
    *,
    preferred_language: str = "auto",
    glossary_path: Path = Path("data/phonetic_aliases.json"),
    conversation_history: Optional[Sequence[Dict[str, str]]] = None,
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
            current_turn_en=cleaned,
        )

    aliases = load_phonetic_aliases(glossary_path)
    normalized_cleaned, canonical_terms, en_extras, native_extras = _apply_glossary_normalization(cleaned, aliases)

    current_turn_en = normalized_cleaned
    en_query = f"{normalized_cleaned} {' '.join(en_extras)}".strip()
    si_query = f"{normalized_cleaned} {' '.join(t for t in native_extras if _SINHALA_CHAR_RE.search(t))}".strip()
    ta_query = f"{normalized_cleaned} {' '.join(t for t in native_extras if _TAMIL_CHAR_RE.search(t))}".strip()

    is_followup = _is_followup_query(cleaned)
    hist_topics, hist_domain, hist_canonical = _extract_history_context(conversation_history, aliases)
    if is_followup and hist_topics:
        en_query = f"{en_query} {' '.join(hist_topics)}".strip()
        for c in hist_canonical:
            if c not in canonical_terms:
                canonical_terms.append(c)

    # Optional Gemini Flash enhancement for complex SinGlish/TanGlish translation, follow-up resolution & emotion
    gemini_domain_hint: Optional[str] = None
    needs: List[Dict[str, Optional[str]]] = []
    if is_gemini_configured():
        try:
            from google.genai import types

            client = get_genai_client()
            glossary_hint = ", ".join(a["canonical_en"] for a in aliases[:20])
            history_block = _format_history_for_prompt(conversation_history)
            domain_lines = "\n".join(
                f"   - {d['domain']}: {d['description']}" for d in get_domain_registry().domain_catalog()
            ) or "   (none registered)"
            prompt = (
                "You are Sub-Agent 1 (Intake & Query Normalizer) for a Sri Lankan Government Civic AI.\n"
                "Tasks:\n"
                "1. Normalize SinGlish, TanGlish, and voice STT mispronunciations "
                "(e.g., 'bee thirty three' -> 'Form B33', 'see r two' -> 'Form CR2', 'grama sevaka' -> 'Grama Niladhari') "
                f"using canonical terms such as: {glossary_hint}.\n"
                "2. If Conversation History is provided and Latest Query is a follow-up (e.g. 'What is the fee for that?', "
                "'Which office do I take it to?'), resolve the referent from history in en/si/ta search queries. "
                "If Latest Query introduces a brand-new topic, do NOT mix in the old topic.\n"
                "3. STRICT NO-HYDE RULE: NEVER invent, guess, or add fees, Rs. amounts, deadlines, or form numbers "
                "not present in Latest Query or Conversation History.\n"
                "4. Translate/normalize ONLY Latest Query into English in 'current_turn_en' (without appending old turn claims).\n"
                "5. Detect language ('en', 'si', or 'ta') and emotion ('grieving_distressed', 'urgent_panicked', "
                "'confused_overwhelmed', 'calm_administrative').\n"
                "6. Set 'domain_hint' to the ONE service domain id below that the query (or resolved follow-up) "
                "is about, or null if none clearly fits:\n"
                f"{domain_lines}\n\n"
                "7. 'needs': if the query (with its stated circumstances) raises SEPARATE matters that different official "
                "procedures cover, list one focused search query for each, at most 3, most urgent first, as objects "
                "with keys en, si, ta, domain (an id above or null). A stated circumstance counts when it triggers its own "
                "procedure: 'my father, a pensioner, died' needs both registering the death and the pension after a "
                "pensioner's death. If there is only one matter, return []. Rule 3 applies here too.\n\n"
                "Return strict JSON with keys: en, si, ta, current_turn_en, canonical_terms, detected_language, emotion, "
                "domain_hint, needs.\n\n"
                f"Conversation History:\n{history_block}\n\n"
                f"Preferred Language: {preferred_language}\n"
                f"Latest Query: {cleaned}"
            )
            resp = client.models.generate_content(
                model=default_model(),
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw = (resp.text or "").strip().strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
            parsed = json.loads(raw)
            en_query = parsed.get("en") or en_query
            si_query = parsed.get("si") or si_query
            ta_query = parsed.get("ta") or ta_query
            current_turn_en = parsed.get("current_turn_en") or current_turn_en
            canonical_terms = sorted(set(canonical_terms) | set(parsed.get("canonical_terms", [])))
            if preferred_language == "auto" and parsed.get("detected_language") in ("en", "si", "ta"):
                detected_lang = parsed["detected_language"]
            if parsed.get("emotion") in (
                "grieving_distressed",
                "urgent_panicked",
                "confused_overwhelmed",
                "calm_administrative",
            ):
                emotion = parsed["emotion"]
            parsed_domain = parsed.get("domain_hint")
            if parsed_domain is None or get_domain_registry().is_known_domain(parsed_domain):
                gemini_domain_hint = parsed_domain
            needs = _valid_needs(parsed.get("needs"))
        except Exception:
            pass

    # Route on the user's own words (raw + English rendering), not on glossary expansions: an alias
    # like "Birth / death / marriage certificates" would otherwise add hits to unrelated domains.
    turn_text = f"{cleaned} {current_turn_en or normalized_cleaned}".lower()
    domain_hint: Optional[str] = gemini_domain_hint
    if domain_hint is None:
        domain_hint = get_domain_registry().detect_domain(turn_text)
        if domain_hint is None and is_followup and hist_domain:
            domain_hint = hist_domain

    return IntakeAnalysis(
        pii_blocked=False,
        pii_types=[],
        detected_language=detected_lang,
        detected_emotion=emotion,
        domain_hint=domain_hint,
        needs=needs,
        normalized_queries=NormalizedQueries(
            canonical_terms=canonical_terms,
            en=en_query,
            si=si_query,
            ta=ta_query,
        ),
        current_turn_en=current_turn_en,
    )
