"""Gemini Live API bidirectional voice helper, TTS synthesis, and push-to-talk transcription."""

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import os
import re
from typing import Optional, Tuple
import wave

from backend.app.schemas import EmotionType

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_MD_SYNTAX_RE = re.compile(r"[*_`#>]+")
_WHITESPACE_RE = re.compile(r"\s+")


def emotion_voice_style_hint(emotion: EmotionType) -> str:
    """Return speaking pace/tone instruction for TTS / Gemini Live audio output."""
    if emotion == "grieving_distressed":
        return "Speak softly, warmly, and at a slow, gentle, unhurried pace suitable for a grieving citizen."
    if emotion == "urgent_panicked":
        return "Speak calmly, clearly, and reassuringly at a steady pace so the first urgent step is easy to follow."
    if emotion == "confused_overwhelmed":
        return "Speak clearly and patiently, pausing briefly between numbered steps."
    return "Speak clearly, politely, and concisely."


def _locale_for_language(language: str) -> str:
    lang = (language or "en").lower()
    if lang == "si":
        return "si-LK"
    if lang == "ta":
        return "ta-IN"
    return "en-US"


def _strip_markdown_for_speech(text: str) -> str:
    """Convert response markdown into clean natural text suitable for TTS."""
    if not text:
        return ""
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", text)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = cleaned.replace("✓", "")
    cleaned = _MD_SYNTAX_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _pcm16_to_wav_base64(
    audio_bytes: bytes,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> str:
    """Wrap raw PCM16 bytes into a RIFF/WAV container and base64-encode it (pass through if already packaged)."""
    if audio_bytes.startswith((b"RIFF", b"ID3", b"OggS", b"\xff\xfb")):
        return base64.b64encode(audio_bytes).decode("ascii")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def transcribe_audio_turn(
    audio_bytes: bytes, mime_type: str = "audio/webm", language_hint: str = "auto"
) -> Tuple[str, str]:
    """Transcribe Sinhala, Tamil, SinGlish, or English voice note via Gemini multimodal."""
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your-gemini-api-key" and audio_bytes:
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


async def _synthesize_via_gemini_live(
    spoken_text: str,
    *,
    language: str,
    emotion: EmotionType,
    api_key: str,
) -> Optional[str]:
    """Synthesize emotion-paced spoken audio using Gemini Live API."""
    from google import genai
    from google.genai import types

    live_model = os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview")
    locale = _locale_for_language(language)
    style_hint = emotion_voice_style_hint(emotion)

    client = genai.Client(api_key=api_key)
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            language_code=locale,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=os.getenv("GEMINI_LIVE_VOICE", "Aoede")
                )
            ),
        ),
        system_instruction=(
            f"You are a Sri Lankan civic voice assistant speaking in locale {locale}. "
            f"{style_hint} Read the user's text aloud verbatim and warmly. "
            "Do not add extra facts, fees, or commentary."
        ),
    )

    pcm_chunks: list[bytes] = []
    async with client.aio.live.connect(model=live_model, config=config) as session:
        await session.send_client_content(
            turns=[types.Content(role="user", parts=[types.Part.from_text(text=spoken_text)])],
            turn_complete=True,
        )
        async for message in session.receive():
            server_content = getattr(message, "server_content", None)
            if not server_content:
                continue
            model_turn = getattr(server_content, "model_turn", None)
            if model_turn and getattr(model_turn, "parts", None):
                for part in model_turn.parts:
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data and getattr(inline_data, "data", None):
                        raw_data = inline_data.data
                        if isinstance(raw_data, str):
                            raw_data = base64.b64decode(raw_data)
                        pcm_chunks.append(raw_data)
            if getattr(server_content, "turn_complete", False):
                break

    if not pcm_chunks:
        return None
    return _pcm16_to_wav_base64(b"".join(pcm_chunks))


def _synthesize_via_google_cloud_tts(
    spoken_text: str,
    *,
    language: str,
    emotion: EmotionType,
) -> Optional[str]:
    """Optional Google Cloud Text-to-Speech fallback for en-US / si-LK / ta-IN."""
    try:
        from google.cloud import texttospeech
    except ImportError:
        return None

    locale = _locale_for_language(language)
    speaking_rate = 0.88 if emotion == "grieving_distressed" else (0.94 if emotion == "confused_overwhelmed" else 1.0)

    client = texttospeech.TextToSpeechClient()
    synthesis_input = texttospeech.SynthesisInput(text=spoken_text)
    voice = texttospeech.VoiceSelectionParams(
        language_code=locale,
        ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL,
    )
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3,
        speaking_rate=speaking_rate,
    )
    response = client.synthesize_speech(input=synthesis_input, voice=voice, audio_config=audio_config)
    if getattr(response, "audio_content", None):
        return base64.b64encode(response.audio_content).decode("ascii")
    return None


async def synthesize_speech_audio_async(
    text: str,
    *,
    language: str = "en",
    emotion: EmotionType = "calm_administrative",
) -> Optional[str]:
    """Generate base64-encoded spoken audio respecting emotion pace and language."""
    spoken_text = _strip_markdown_for_speech(text)
    if not spoken_text:
        return None

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your-gemini-api-key":
        try:
            audio_b64 = await _synthesize_via_gemini_live(
                spoken_text,
                language=language,
                emotion=emotion,
                api_key=api_key,
            )
            if audio_b64:
                return audio_b64
        except Exception:
            pass

    if os.getenv("ENABLE_GOOGLE_CLOUD_TTS", "false").lower() == "true" or os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        try:
            return await asyncio.to_thread(
                _synthesize_via_google_cloud_tts,
                spoken_text,
                language=language,
                emotion=emotion,
            )
        except Exception:
            pass

    return None


def synthesize_speech_audio(
    text: str,
    *,
    language: str = "en",
    emotion: EmotionType = "calm_administrative",
) -> Optional[str]:
    """Synchronous wrapper for emotion-paced TTS synthesis."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(synthesize_speech_audio_async(text, language=language, emotion=emotion))

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            lambda: asyncio.run(synthesize_speech_audio_async(text, language=language, emotion=emotion))
        ).result()
