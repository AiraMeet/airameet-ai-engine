"""Baseline transcription normalization shared by scoring and inference."""

import re
import unicodedata

_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    """Apply NFKC, Arabic cleanup, lowercase, punctuation removal and spacing."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = _ARABIC_DIACRITICS.sub("", value).replace("ـ", "")
    value = re.sub("[أإآ]", "ا", value).replace("ى", "ي")
    value = _PUNCTUATION.sub(" ", value)
    value = value.replace("_", " ")
    return _WHITESPACE.sub(" ", value).strip()
