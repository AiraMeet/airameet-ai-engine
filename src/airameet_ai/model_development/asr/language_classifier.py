"""Classify reference text into the baseline's four language groups."""

import re

_ARABIC = re.compile(r"[\u0600-\u06ff]")
_LATIN = re.compile(r"[A-Za-z]")


def classify_language(text: object) -> str:
    """Return arabic, english, code_switched, or other from script presence."""
    value = "" if text is None else str(text)
    has_arabic = bool(_ARABIC.search(value))
    has_latin = bool(_LATIN.search(value))
    if has_arabic and has_latin:
        return "code_switched"
    if has_arabic:
        return "arabic"
    if has_latin:
        return "english"
    return "other"
