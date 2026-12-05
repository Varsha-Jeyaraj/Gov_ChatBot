"""Sub-Agent 3: Emotion-aware empathetic answer synthesizer with strict grounding & URL checks."""

import os
from typing import Iterable, List, Optional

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
) -> tuple[str, List[Citation]]:
    """Generate emotion-adapted response strictly grounded in retrieved sections & allowlisted URLs."""
    lang = target_language if target_language in ("en", "si", "ta") else "en"
    prefix = _EMPATHY_PREFIX.get(emotion, _EMPATHY_PREFIX["calm_administrative"]).get(lang, "")

    if not sections or confidence == "insufficient_evidence":
        if triage_prompt:
            msg = f"{prefix}{triage_prompt}"
            return msg, []
        refusal = (
            f"{prefix}I could not find a verified official Sri Lankan government source for that specific query "
            "in the current knowledge base. Please verify directly with the relevant department (e.g., "
            "Registrar General's Department or your Divisional Secretariat)."
        )
        return refusal, []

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

            client = genai.Client(api_key=api_key)
            context_blocks = "\n\n---\n\n".join(
                f"Source: {s.title} ({s.source_url}, effective {s.effective_from}, status={s.status})\n{s.full_markdown}"
                for s in sections[:4]
            )
            tone_instruction = (
                "User is grieving or distressed: keep the answer calm, brief, and focus on the immediate 1-2 next steps."
                if emotion in ("grieving_distressed", "urgent_panicked")
                else "Be clear, structured, and concise."
            )
            prompt = (
                f"Answer in language '{lang}' using ONLY facts from the verified sources below. "
                f"{tone_instruction} Never invent fees, deadlines, or URLs. "
                "Add a short reminder at the end to verify against official notices.\n\n"
                f"Question: {user_query}\n\n"
                f"Verified Sources:\n{context_blocks}"
            )
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=prompt,
            )
            body = (resp.text or "").strip()
        except Exception:
            body = ""

    if not body:
        # Extractive grounded fallback when offline or without API key
        top = sections[0]
        body = f"**{top.title}** *(Effective: {top.effective_from})*\n\n{top.full_markdown[:900]}"
        if emotion in ("grieving_distressed", "urgent_panicked") and len(body) > 450:
            body = body[:450].rsplit(".", 1)[0] + "."
        body += "\n\n*Official guidance summary. Verify with your Divisional Secretariat before filing.*"

    if newly_struck_items:
        body += f"\n\n✓ Updated your To-Do checklist ({len(newly_struck_items)} step marked complete)."
    if triage_prompt:
        body += f"\n\n{triage_prompt}"

    full_markdown = f"{prefix}{body}".strip()
    sanitized_md, _ = validate_output_urls(full_markdown, url_allowlist)
    return sanitized_md, citations
