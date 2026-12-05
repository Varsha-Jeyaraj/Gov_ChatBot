"""Gemini Live API bidirectional voice helper + push-to-talk transcription fallback."""

import os
from typing import Tuple

from backend.app.schemas import EmotionType


def emotion_voice_style_hint(emotion: EmotionType) -> str:
    """Return speaking pace/tone instruction for TTS / Gemini Live audio output."""
    if emotion in ("grieving_distressed", "urgent_panicked"):
        return "Speak softly, warmly, and at a calm, unhurried pace suitable for a grieving citizen."
    if emotion == "confused_overwhelmed":
        return "Speak clearly and patiently, pausing briefly between numbered steps."
    return "Speak clearly, politely, and concisely."


def transcribe_audio_turn(audio_bytes: bytes, mime_type: str = "audio/webm", language_hint: str = "auto") -> Tuple[str, str]:
    """Transcribe Sinhala, Tamil, SinGlish, or English voice note via Gemini multimodal."""
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your-gemini-api-key":
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            prompt = (
                "Transcribe this Sri Lankan citizen voice note accurately. Preserve Sinhala, Tamil, or "
                f"English words faithfully (language hint: {language_hint}). Return ONLY the transcript text."
            )
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=[types.Part.from_bytes(data=audio_bytes, mime_type=mime_type), prompt],
            )
            transcript = (resp.text or "").strip()
            if transcript:
                return transcript, language_hint
        except Exception:
            pass
    return "[Voice note received — configure GEMINI_API_KEY for live transcription]", language_hint
