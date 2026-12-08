"""Shared Google Gen AI client for Backend A (embeddings, rerank, OCR, fact-diff, glossary).

Two auth modes, selected with GEMINI_BACKEND:
  * "vertex" -> Vertex AI on your GCP project (spends GCP credits). Auth via either
                VERTEX_API_KEY (express mode) or GOOGLE_APPLICATION_CREDENTIALS
                (service-account JSON) + GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION.
  * "studio" -> Google AI Studio with GEMINI_API_KEY (default).

We deliberately do NOT use the SDK's GOOGLE_GENAI_USE_VERTEXAI env var: the SDK reads it
globally, which would silently flip Backend B's `genai.Client(api_key=...)` calls to Vertex.
"""

from functools import lru_cache
import json
import os
import random
import time
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")

_PLACEHOLDERS = {"", "your-gemini-api-key", "your-gcp-project-id"}
_RETRYABLE_CODES = {429, 500, 502, 503, 504}


def _env(name: str, default: str = "") -> str:
    value = (os.getenv(name) or default).strip()
    return "" if value in _PLACEHOLDERS else value


def gemini_backend() -> str:
    """Return the configured Gemini auth mode: 'vertex' or 'studio'."""
    return _env("GEMINI_BACKEND", "studio").lower()


def is_gemini_configured() -> bool:
    """True when credentials exist for the selected Gemini backend."""
    if gemini_backend() == "vertex":
        return bool(_env("VERTEX_API_KEY") or _env("GOOGLE_CLOUD_PROJECT"))
    return bool(_env("GEMINI_API_KEY"))


@lru_cache(maxsize=1)
def get_genai_client():
    """Build (once) a google-genai Client for Vertex AI or AI Studio."""
    from google import genai

    if gemini_backend() == "vertex":
        vertex_key = _env("VERTEX_API_KEY")
        if vertex_key:
            return genai.Client(vertexai=True, api_key=vertex_key)
        project = _env("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise RuntimeError(
                "GEMINI_BACKEND=vertex needs VERTEX_API_KEY, or GOOGLE_CLOUD_PROJECT plus "
                "GOOGLE_APPLICATION_CREDENTIALS pointing at a service-account JSON key."
            )
        return genai.Client(
            vertexai=True,
            project=project,
            location=_env("GOOGLE_CLOUD_LOCATION", "global"),
        )

    api_key = _env("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (or set GEMINI_BACKEND=vertex).")
    return genai.Client(vertexai=False, api_key=api_key)


def with_retry(fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 2.0) -> T:
    """Call fn, retrying with jittered exponential backoff on rate-limit / transient errors."""
    from google.genai import errors

    for attempt in range(attempts):
        try:
            return fn()
        except errors.APIError as exc:
            if getattr(exc, "code", None) not in _RETRYABLE_CODES or attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2**attempt) + random.uniform(0, 1))
    raise RuntimeError("unreachable")


def default_model() -> str:
    return _env("GEMINI_MODEL", "gemini-3.5-flash")


def generate_json(
    prompt: Any,
    *,
    model: Optional[str] = None,
    schema: Any = None,
    temperature: float = 0.0,
    thinking_budget: Optional[int] = None,
) -> Any:
    """Run generate_content in JSON mode and return the parsed object."""
    from google.genai import types

    config_kwargs: dict = {
        "response_mime_type": "application/json",
        "temperature": temperature,
    }
    if schema is not None:
        config_kwargs["response_schema"] = schema
    if thinking_budget is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)

    client = get_genai_client()
    resp = with_retry(
        lambda: client.models.generate_content(
            model=model or default_model(),
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
    )
    return json.loads(resp.text or "null")


def generate_text(prompt: Any, *, model: Optional[str] = None, temperature: float = 0.0) -> str:
    """Run plain-text generate_content (used for OCR transcription)."""
    from google.genai import types

    client = get_genai_client()
    resp = with_retry(
        lambda: client.models.generate_content(
            model=model or default_model(),
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
    )
    return resp.text or ""
