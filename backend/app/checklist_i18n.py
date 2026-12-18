"""Show To-Do checklists in the user's language.

The checklist saved per session stays in English: step ids, strike keywords and document types all
match against it. Only the copy returned to the client is translated, using:

1. ``pack["i18n"][lang][pathway_id]`` - translations stored in the pack (written by
   ``backend/scripts/translate_checklists.py``), used only while their ``source_hash`` still
   matches the English text, so an admin edit to a step never shows a stale translation;
2. otherwise a Gemini translation, cached in memory per pathway, language and English text;
3. otherwise English.

Steps added from a chat answer carry their own translation, with 2 and 3 as the fallback.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from typing import Dict, List, Optional

from backend.app.schemas import ChecklistState
from backend.rag.gemini_client import default_model, get_genai_client, is_gemini_configured

logger = logging.getLogger(__name__)

TRANSLATED_LANGUAGES = ("si", "ta")

_LANGUAGE_INSTRUCTIONS = {
    "si": "Sri Lankan Sinhala, in the formal written style used on Sri Lankan government forms and notices",
    "ta": (
        "Sri Lankan Tamil (not Indian Tamil), in the formal written style used by Sri Lankan government "
        "offices, using Sri Lankan terms such as பிரதேச செயலகம் (Divisional Secretariat) and "
        "கிராம உத்தியோகத்தர் (Grama Niladhari)"
    ),
}

_EVIDENCE_NOTES = {
    "Confirmed via chat": {"si": "කතාබහ හරහා තහවුරු කළා", "ta": "உரையாடல் மூலம் உறுதிப்படுத்தப்பட்டது"},
    "Confirmed via voice": {"si": "හඬ හරහා තහවුරු කළා", "ta": "குரல் மூலம் உறுதிப்படுத்தப்பட்டது"},
    "Manually checked by user": {"si": "ඔබ විසින් සලකුණු කළා", "ta": "நீங்கள் குறித்தது"},
}
_DOC_EVIDENCE_RE = re.compile(r"^Verified via uploaded ([A-Z0-9_]+)(.*)$", re.DOTALL)
_DOC_EVIDENCE = {"si": "උඩුගත කළ {doc} මගින් තහවුරු කළා", "ta": "பதிவேற்றிய {doc} மூலம் சரிபார்க்கப்பட்டது"}

_STRUCK_NOTICE = {
    "en": "✓ Updated your To-Do checklist ({n} step marked complete).",
    "si": "✓ ඔබේ කළ යුතු ලැයිස්තුව යාවත්කාලීන කළා (පියවර {n}ක් සම්පූර්ණ ලෙස සලකුණු කළා).",
    "ta": "✓ உங்கள் செய்ய வேண்டிய பட்டியல் புதுப்பிக்கப்பட்டது ({n} படி முடிந்ததாகக் குறிக்கப்பட்டது).",
}

_cache: Dict[tuple, dict] = {}
_cache_lock = threading.Lock()


def struck_notice(language: str, count: int) -> str:
    """Line appended to an answer when chat or voice ticks off checklist steps."""
    return _STRUCK_NOTICE.get(language, _STRUCK_NOTICE["en"]).format(n=count)


def pathway_source(pack: dict, pathway_id: str) -> Optional[dict]:
    """The English text of one pathway that gets translated (never ids or matching keywords)."""
    pdef = pack.get("pathways", {}).get(pathway_id)
    if not pdef:
        return None
    return {
        "workflow_title": pack.get("workflow_title", ""),
        "pathway_label": pdef.get("pathway_label", ""),
        "steps": {
            s["step_id"]: {
                "title": s.get("title", ""),
                "description": s.get("description", ""),
                "deadline_badge": s.get("deadline_badge") or "",
                "required_docs": list(s.get("required_docs", [])),
            }
            for s in pdef.get("steps", [])
        },
    }


def quick_replies_source(pack: dict) -> List[str]:
    return list(pack.get("quick_replies", []))


def source_hash(source) -> str:
    raw = json.dumps(source, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _shape_matches(source: dict, translated: dict) -> bool:
    """A translation must cover every step, with the same number of required documents."""
    if not isinstance(translated, dict) or not isinstance(translated.get("steps"), dict):
        return False
    for step_id, src in source["steps"].items():
        tr = translated["steps"].get(step_id)
        if not isinstance(tr, dict) or not tr.get("title"):
            return False
        if len(tr.get("required_docs") or []) != len(src["required_docs"]):
            return False
    return bool(translated.get("workflow_title"))


def translate_with_gemini(source, language: str):
    """Translate a pathway dict or a list of strings with Gemini; None if unavailable or malformed."""
    if language not in TRANSLATED_LANGUAGES or not is_gemini_configured():
        return None
    try:
        from google.genai import types

        prompt = (
            f"Translate every string value in this JSON into {_LANGUAGE_INSTRUCTIONS[language]}. "
            "Keep the JSON structure and every key exactly as given, and keep list lengths the same. "
            "Keep form numbers (e.g. B33, B6), fees (Rs. 60.00), numbers and acronyms (NIC, GN, CHDR) as they are. "
            "Leave empty strings empty. Return only the JSON.\n\n"
            + json.dumps(source, ensure_ascii=False)
        )
        resp = get_genai_client().models.generate_content(
            model=default_model(),
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json"),
        )
        translated = json.loads(resp.text or "")
    except Exception as exc:  # network, quota or bad JSON: fall back to English
        logger.warning("checklist translation to %s failed: %s", language, exc)
        return None
    if isinstance(source, list):
        ok = isinstance(translated, list) and len(translated) == len(source) and all(translated)
        return translated if ok else None
    return translated if _shape_matches(source, translated) else None


def _stored(pack: dict, language: str, key: str, digest: str):
    entry = (pack.get("i18n") or {}).get(language, {}).get(key)
    if isinstance(entry, dict) and entry.get("source_hash") == digest:
        return entry.get("value")
    return None


def _translated(pack: dict, language: str, key: str, source):
    digest = source_hash(source)
    stored = _stored(pack, language, key, digest)
    if stored is not None:
        return stored
    cache_key = (pack.get("workflow_id"), key, language, digest)
    with _cache_lock:
        if cache_key in _cache:
            return _cache[cache_key]
    result = translate_with_gemini(source, language)
    if result is not None:
        with _cache_lock:
            _cache[cache_key] = result
    return result


def translate_pathway(pack: dict, pathway_id: str, language: str) -> Optional[dict]:
    source = pathway_source(pack, pathway_id)
    if not source or language not in TRANSLATED_LANGUAGES:
        return None
    return _translated(pack, language, f"pathway:{pathway_id}", source)


def localize_quick_replies(pack: Optional[dict], language: str) -> List[str]:
    source = quick_replies_source(pack or {})
    if not source or language not in TRANSLATED_LANGUAGES:
        return source
    return _translated(pack, language, "quick_replies", source) or source


def _localize_evidence(note: Optional[str], language: str) -> Optional[str]:
    if not note:
        return note
    if note in _EVIDENCE_NOTES:
        return _EVIDENCE_NOTES[note][language]
    m = _DOC_EVIDENCE_RE.match(note)
    if m:
        return _DOC_EVIDENCE[language].format(doc=m.group(1)) + m.group(2)
    return note


def _localize_added_steps(state: ChecklistState, language: str) -> None:
    """Translate (in place) the steps that came from a chat answer rather than the pack."""
    added = [s for s in state.steps if s.added]
    missing = {
        s.step_id: {
            "title": s.title,
            "description": s.description,
            "deadline_badge": s.deadline_badge or "",
            "required_docs": s.required_docs,
        }
        for s in added
        if language not in s.translations
    }
    fetched: dict = {}
    if missing:  # the user switched language after these steps were added
        source = {"workflow_title": state.workflow_title, "steps": missing}
        fetched = (_translated({}, language, "added", source) or {}).get("steps", {})
    for step in added:
        tr = step.translations.get(language)
        text = tr.model_dump() if tr else fetched.get(step.step_id)
        if not text:
            continue
        step.title = text.get("title") or step.title
        step.description = text.get("description") or step.description
        if step.deadline_badge:
            step.deadline_badge = text.get("deadline_badge") or step.deadline_badge
        if len(text.get("required_docs") or []) == len(step.required_docs):
            step.required_docs = text["required_docs"]


def localize_state(state: Optional[ChecklistState], pack: Optional[dict]) -> Optional[ChecklistState]:
    """Return a copy of the saved (English) checklist in ``state.language``."""
    if state is None or state.language not in TRANSLATED_LANGUAGES:
        return state
    language = state.language
    out = state.model_copy(deep=True)
    for step in out.steps:
        step.evidence_note = _localize_evidence(step.evidence_note, language)
    _localize_added_steps(out, language)
    out.workflow_title = state.title_translations.get(language) or out.workflow_title
    tr = translate_pathway(pack, state.pathway_id, language) if pack and state.pathway_id else None
    if not tr:
        return out
    out.workflow_title = tr.get("workflow_title") or out.workflow_title
    out.pathway_label = tr.get("pathway_label") or out.pathway_label
    for step in out.steps:
        ts = tr["steps"].get(step.step_id)
        if not ts:
            continue
        step.title = ts.get("title") or step.title
        step.description = ts.get("description") or step.description
        if step.deadline_badge:
            step.deadline_badge = ts.get("deadline_badge") or step.deadline_badge
        docs = ts.get("required_docs") or []
        if len(docs) == len(step.required_docs):
            step.required_docs = docs
    return out
