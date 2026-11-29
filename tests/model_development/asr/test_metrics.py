from airameet_ai.model_development.asr.metrics import (
    calculate_scorecard,
    corpus_error_rate,
)


def test_wer_cer_cases():
    assert corpus_error_rate(["same"], ["same"]) == 0
    assert corpus_error_rate(["a b"], ["a c"]) == 0.5
    assert corpus_error_rate(["a b"], ["a b c"]) == 0.5
    assert corpus_error_rate(["a b"], ["a"]) == 0.5
    assert corpus_error_rate([], []) == 0


def test_groups_and_runtime():
    rows = [
        {
            "status": "success",
            "language_group": "arabic",
            "reference": "hi",
            "prediction": "hi",
            "audio_duration": 2,
            "inference_time": 1,
            "rtf": 0.5,
        }
    ]
    score = calculate_scorecard(rows)
    assert score["overall"]["Samples"] == 1
    assert score["arabic"]["Overall RTF"] == 0.5
