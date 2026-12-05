"""Unicode normalization and Sinhala/Tamil-safe tokenization utilities."""

import hashlib
import re
import unicodedata
from typing import Dict, List

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_unicode_nfc(text: str) -> str:
    """Normalize text to NFC and collapse redundant whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_for_lexical_index(text: str) -> str:
    """Apply NFC and strip zero-width joiners so variant Sinhala/Tamil spellings match."""
    nfc = normalize_unicode_nfc(text)
    return _ZERO_WIDTH_RE.sub("", nfc).lower()


def unicode_category_tokens(text: str) -> List[str]:
    """Tokenize using Unicode Letter/Mark/Number categories instead of ASCII \\w.

    Python's regex \\w splits Sinhala and Tamil combining vowel signs (category Mn/Mc),
    corrupting words during BM25 tokenization.
    """
    normalized = normalize_for_lexical_index(text)
    tokens: List[str] = []
    current: List[str] = []

    for ch in normalized:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []

    if current:
        tokens.append("".join(current))
    return tokens


def char_ngram_sparse_vector(text: str, min_n: int = 3, max_n: int = 5) -> Dict[int, float]:
    """Build deterministic hashed sparse term-frequency vector over character n-grams.

    Character n-grams outperform word-level BM25 on agglutinative Sinhala and Tamil
    case suffixes and tolerate minor SinGlish/TanGlish spelling drift.
    """
    tokens = unicode_category_tokens(text)
    counts: Dict[int, float] = {}

    for tok in tokens:
        # Include the full token as an exact feature plus character n-grams.
        grams = [tok]
        padded = f"<{tok}>"
        for n in range(min_n, max_n + 1):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    grams.append(padded[i : i + n])

        for g in grams:
            bucket = int(hashlib.blake2b(g.encode("utf-8"), digest_size=4).hexdigest(), 16)
            counts[bucket] = counts.get(bucket, 0.0) + 1.0

    return counts


def compute_sha256(text: str) -> str:
    """Compute canonical SHA-256 hex digest over normalized text."""
    return hashlib.sha256(normalize_unicode_nfc(text).encode("utf-8")).hexdigest()
