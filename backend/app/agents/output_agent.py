"""Sub-Agent 3: Emotion-aware empathetic answer synthesizer with strict grounding & URL checks."""

import os
import re
from typing import Dict, Iterable, List, Optional, Sequence

from backend.app.schemas import Citation, EmotionType
from backend.rag.guardrails import validate_output_urls
from backend.rag.retriever import RetrievedSection

_EMPATHY_PREFIX = {
    "grieving_distressed": {
        "en": "I am very sorry for your loss. Let's take this one small step at a time—you don't have to remember everything at once.\n\n",
        "si": "ඔබේ වියෝව ගැන මම අතිශයින් කණගාටු වෙමි. අපි මෙය පියවරෙන් පියවර සරලව කරගනිමු.\n\n",
        "ta": "உங்கள் இழப்புக்கு எனது ஆழ்ந்த இரங்கல்கள். இதை ஒன்றன் பின் ஒன்றாக எளிமையாகப் பார்ப்போம்.\n\n",
    },
    "urgent_panicked": {
        "en": "I understand this is urgent. Here is the immediate first step to take right now:\n\n",
        "si": "මෙය හදිසි අවස්ථාවක් බව මට වැටහේ. දැන්ම කළ යුතු පළමු පියවර මෙයයි:\n\n",
        "ta": "இது அவசரமான சூழல் என்பதைப் புரிந்துகொள்கிறேன். உடனடியாகச் செய்ய வேண்டிய முதல் படி:\n\n",
    },
    "confused_overwhelmed": {
        "en": "Don't worry—here is a clear, simple breakdown based on official Sri Lankan guidance:\n\n",
        "si": "කලබල නොවන්න—නිල රජයේ උපදෙස් අනුව පැහැදිලි පියවර මෙසේය:\n\n",
        "ta": "கவலைப்பட வேண்டாம்—அதிகாரப்பூர்வ வழிகாட்டுதலின்படி எளிய படிகள் இதோ:\n\n",
    },
    "calm_administrative": {
        "en": "",
        "si": "",
        "ta": "",
    },
}


def _format_conversation_history(conversation_history: Optional[Sequence[Dict[str, str]]]) -> str:
    if not conversation_history:
        return ""
    lines: List[str] = []
    for msg in list(conversation_history)[-10:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()[:500]
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _extractive_relevant_excerpt(user_query: str, sections: List[RetrievedSection], max_chars: int) -> str:
    """Return unbroken parent section when concise, or pick best-matching lines when longer than max_chars."""
    top = sections[0]
    if len(top.full_markdown) <= max_chars:
        return f"**{top.title}** *(Effective: {top.effective_from})*\n\n{top.full_markdown}"

    query_tokens = {
        tok for tok in re.findall(r"[A-Za-z0-9\u0D80-\u0DFF\u0B80-\u0BFF]{3,}", user_query.lower())
        if tok not in {"what", "when", "where", "which", "that", "this", "does", "have", "with", "from"}
    }
    if query_tokens:
        # Split on newlines or sentence boundaries while avoiding abbreviations like "Rs." or "No."
        candidates = [
            s.strip()
            for s in re.split(r"\n+|(?<!\bRs)(?<!\bNo)(?<!\bDr)(?<!\bMr)(?<=[.!?])\s+", top.full_markdown)
            if s.strip()
        ]
        scored = sorted(
            candidates,
            key=lambda line: sum(1 for tok in query_tokens if tok in line.lower()),
            reverse=True,
        )
        if scored and sum(1 for tok in query_tokens if tok in scored[0].lower()) > 0:
            excerpt = " ".join(scored[:2])
            if len(excerpt) <= max_chars:
                return f"**{top.title}** *(Effective: {top.effective_from})*\n\n{excerpt}"

    body_text = top.full_markdown[:max_chars]
    if len(top.full_markdown) > max_chars and "." in body_text:
        body_text = body_text.rsplit(".", 1)[0] + "."
    return f"**{top.title}** *(Effective: {top.effective_from})*\n\n{body_text}"


def synthesize_empathetic_answer(
    *,
    user_query: str,
    target_language: str,
    emotion: EmotionType,
    sections: List[RetrievedSection],
    confidence: str,
    url_allowlist: Iterable[str],
    triage_prompt: Optional[str] = None,
    newly_struck_items: Optional[List[str]] = None,
    conversation_history: Optional[Sequence[Dict[str, str]]] = None,
) -> tuple[str, List[Citation]]:
    """Generate emotion-adapted response strictly grounded in retrieved sections & allowlisted URLs."""
    lang = target_language if target_language in ("en", "si", "ta") else "en"
    prefix = _EMPATHY_PREFIX.get(emotion, _EMPATHY_PREFIX["calm_administrative"]).get(lang, "")

    if not sections or confidence == "insufficient_evidence":
        if triage_prompt:
            msg, _ = validate_output_urls(f"{prefix}{triage_prompt}", url_allowlist)
            return msg, []
        refusal = (
            f"{prefix}I could not find a verified official Sri Lankan government source for that specific query "
            "in the current knowledge base. Please verify directly with the relevant department (e.g., "
            "Registrar General's Department or your Divisional Secretariat)."
        )
        sanitized_refusal, _ = validate_output_urls(refusal, url_allowlist)
        return sanitized_refusal, []

    citations = [
        Citation(
            id=sec.node_id,
            title=sec.title,
            department=sec.department,
            source_url=sec.source_url,
            page_number=sec.page_no,
            quoted_span=sec.matched_snippet,
            effective_from=sec.effective_from,
            status="superseded" if sec.status == "superseded" else "active",
        )
        for sec in sections[:4]
    ]

    api_key = os.getenv("GEMINI_API_KEY")
    body = ""
    if api_key and api_key != "your-gemini-api-key":
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            context_blocks = "\n\n---\n\n".join(
                f"Source [{idx + 1}]: {s.title} ({s.source_url}, effective {s.effective_from}, status={s.status})\n{s.full_markdown}"
                for idx, s in enumerate(sections[:4])
            )
            history_block = _format_conversation_history(conversation_history)
            if emotion == "grieving_distressed":
                tone_instruction = (
                    "User is grieving or distressed. An empathetic opening is already prepended—do NOT repeat condolences. "
                    "Keep the answer gentle, brief, and focus ONLY on the immediate 1-2 next steps first."
                )
            elif emotion == "urgent_panicked":
                tone_instruction = (
                    "User is in an urgent situation. Give the immediate 1-2 actions right away in short, clear bullet points."
                )
            else:
                tone_instruction = "Be clear, structured, and concise."

            history_section = f"Recent Conversation History:\n{history_block}\n\n" if history_block else ""
            prompt = (
                f"Answer in language '{lang}' using ONLY facts from the Verified Sources below "
                "(and Conversation History for resolving follow-up references like 'that' or 'it'). "
                f"{tone_instruction} "
                "STRICT GROUNDING: Never invent fees, deadlines, offices, form numbers, or URLs. "
                "Only mention URLs if they appear verbatim in Verified Sources. "
                "Add a short reminder at the end to verify against official notices.\n\n"
                f"{history_section}"
                f"Current Question: {user_query}\n\n"
                f"Verified Sources:\n{context_blocks}"
            )
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )
            body = (resp.text or "").strip()
        except Exception:
            body = ""

    if not body:
        # Extractive grounded fallback when offline or without API key
        max_chars = 420 if emotion in ("grieving_distressed", "urgent_panicked") else 900
        body = _extractive_relevant_excerpt(user_query, sections, max_chars=max_chars)
        body += "\n\n*Official guidance summary. Verify with your Divisional Secretariat before filing.*"

    if newly_struck_items:
        body += f"\n\n✓ Updated your To-Do checklist ({len(newly_struck_items)} step marked complete)."
    if triage_prompt:
        body += f"\n\n{triage_prompt}"

    full_markdown = f"{prefix}{body}".strip()
    sanitized_md, _ = validate_output_urls(full_markdown, url_allowlist)
    return sanitized_md, citations
