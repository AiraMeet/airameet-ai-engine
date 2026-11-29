import pytest

from airameet_ai.model_development.asr.text_normalizer import normalize_text


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("مُحَمَّد", "محمد"),
        ("أإآٱ", "اااٱ"),
        ("على", "علي"),
        ("HELLO, World!", "hello world"),
        ("a ـ b", "a b"),
        ("  مرحبا\n  Hello  123 ", "مرحبا hello 123"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalization(source, expected):
    assert normalize_text(source) == expected
