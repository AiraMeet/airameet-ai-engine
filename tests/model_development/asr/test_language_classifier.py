from airameet_ai.model_development.asr.language_classifier import classify_language


def test_groups():
    assert classify_language("مرحبا") == "arabic"
    assert classify_language("hello 123") == "english"
    assert classify_language("مرحبا hello") == "code_switched"
    assert classify_language("123 !!!") == "other"
