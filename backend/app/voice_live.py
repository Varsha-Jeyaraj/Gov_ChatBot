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
from backend.rag.gemini_client import default_model, get_genai_client, is_gemini_configured, live_location

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_MD_SYNTAX_RE = re.compile(r"[*_`#>]+")
_WHITESPACE_RE = re.compile(r"\s+")

# Shared by Gemini Live and the Gemini-TTS fallback so both speak with the same accent.
SRI_LANKAN_ACCENT_INSTRUCTION = (
    "Always speak with a natural Sri Lankan accent, as a friendly Sri Lankan government "
    "officer would, whether the text is in English, Sinhala, or Tamil. For English, use "
    "Sri Lankan English pronunciation and rhythm, not American or British."
)

# Tamil only: Gemini voices default to an Indian accent (there is no ta-LK Gemini voice) and
# colloquial spoken forms, so ask explicitly for Sri Lankan, written-form pronunciation.
SRI_LANKAN_TAMIL_INSTRUCTION = (
    "Speak Tamil exactly as a native Sri Lankan Tamil speaker from Jaffna (Yazhpanam) would. "
    "Use Sri Lankan (Eelam) Tamil pronunciation and intonation: clear, fuller vowels, crisp "
    "consonants, a flatter, gentler melody. Do NOT use an Indian or Chennai Tamil accent or "
    "Tamil Nadu intonation. Pronounce every word fully and correctly as it is written in formal "
    "Tamil, including the final vowel or syllable of each word; never shorten words to "
    "colloquial spoken forms. For example, தேவை is pronounced 'thēvai', never 'thēva'."
)

# Per-language default voices (prebuilt Gemini voices, valid for both Live and Gemini-TTS).
# Charon was picked by ear as the most Sri Lankan-sounding Tamil voice.
_DEFAULT_VOICE_BY_LANGUAGE = {"ta": "Charon"}


def accent_instruction(language: str) -> str:
    """Return the Sri Lankan accent/pronunciation instruction for the response language."""
    if (language or "en").lower() == "ta":
        return f"{SRI_LANKAN_ACCENT_INSTRUCTION} {SRI_LANKAN_TAMIL_INSTRUCTION}"
    return SRI_LANKAN_ACCENT_INSTRUCTION


def voice_for_language(language: str) -> str:
    """Prebuilt voice name: GEMINI_VOICE_<LANG> override, then per-language default, then GEMINI_LIVE_VOICE."""
    lang = (language or "en").lower()
    override = os.getenv(f"GEMINI_VOICE_{lang.upper()}")
    if override:
        return override
    return _DEFAULT_VOICE_BY_LANGUAGE.get(lang) or os.getenv("GEMINI_LIVE_VOICE", "Aoede")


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


def audio_mime_type(audio_b64: Optional[str]) -> Optional[str]:
    """MIME type of base64 audio from synthesize_speech_audio*: WAV (Gemini Live) or MP3 (Gemini-TTS)."""
    if not audio_b64:
        return None
    return "audio/wav" if audio_b64.startswith("UklGR") else "audio/mpeg"


def transcribe_audio_turn(
    audio_bytes: bytes, mime_type: str = "audio/webm", language_hint: str = "auto"
) -> Tuple[str, str]:
    """Transcribe Sinhala, Tamil, SinGlish, or English voice note via Gemini multimodal."""
    if is_gemini_configured() and audio_bytes:
        try:
            from google.genai import types

            client = get_genai_client()
            prompt = (
                "Transcribe this Sri Lankan citizen voice note accurately. Preserve Sinhala, Tamil, or "
                f"English words faithfully (language hint: {language_hint}). Return ONLY the transcript text."
            )
            resp = client.models.generate_content(
                model=default_model(),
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
    api_key: Optional[str] = None,  # kept for compatibility; auth comes from gemini_client
) -> Optional[str]:
    """Synthesize emotion-paced spoken audio using Gemini Live API."""
    from google.genai import types

    live_model = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
    locale = _locale_for_language(language)
    style_hint = emotion_voice_style_hint(emotion)

    client = get_genai_client(location=live_location())
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            language_code=locale,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_for_language(language))
            ),
        ),
        system_instruction=(
            f"You are a Sri Lankan civic voice assistant speaking in locale {locale}. "
            f"{accent_instruction(language)} "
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


def _synthesize_via_gemini_tts(
    spoken_text: str,
    *,
    language: str,
    emotion: EmotionType,
) -> Optional[str]:
    """Gemini-TTS fallback (Cloud Text-to-Speech, Gemini voices) for en-US / si-LK / ta-IN.

    Unlike classic Cloud TTS voices, Gemini-TTS supports si-LK (preview) and takes a natural-language
    style prompt, so the Sri Lankan accent and emotion pacing carry over from the Live path.
    Auth uses Application Default Credentials (GOOGLE_APPLICATION_CREDENTIALS).
    """
    try:
        from google.cloud import texttospeech
    except ImportError:
        return None

    locale = _locale_for_language(language)
    style_prompt = (
        f"{accent_instruction(language)} {emotion_voice_style_hint(emotion)} "
        "Read the text aloud verbatim and warmly."
    )

    client = texttospeech.TextToSpeechClient()
    synthesis_input = texttospeech.SynthesisInput(text=spoken_text, prompt=style_prompt)
    voice = texttospeech.VoiceSelectionParams(
        language_code=locale,
        name=voice_for_language(language),
        model_name=os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-tts"),
    )
    audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.MP3)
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

    if is_gemini_configured():
        try:
            audio_b64 = await _synthesize_via_gemini_live(
                spoken_text,
                language=language,
                emotion=emotion,
            )
            if audio_b64:
                return audio_b64
        except Exception:
            pass

    if os.getenv("ENABLE_GOOGLE_CLOUD_TTS", "false").lower() == "true" or os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        try:
            return await asyncio.to_thread(
                _synthesize_via_gemini_tts,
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
