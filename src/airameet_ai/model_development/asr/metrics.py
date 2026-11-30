"""Corpus WER/CER and runtime metrics for ASR predictions."""

from collections.abc import Iterable
from typing import Any

from airameet_ai.model_development.asr.text_normalizer import normalize_text


def _edit_distance(left: list[str], right: list[str]) -> int:
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = current
    return row[-1]


def corpus_error_rate(
    references: list[str], predictions: list[str], unit: str = "word"
) -> float:
    """Compute corpus-level WER or CER using normalized text and jiwer when installed."""
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have equal lengths")
    if not references:
        return 0.0
    refs = [normalize_text(text) for text in references]
    hyps = [normalize_text(text) for text in predictions]
    try:
        from jiwer import cer, wer

        metric = wer if unit == "word" else cer
        return float(metric(refs, hyps))
    except ImportError:
        denom = errors = 0
        for ref, hyp in zip(refs, hyps, strict=True):
            a = ref.split() if unit == "word" else list(ref)
            b = hyp.split() if unit == "word" else list(hyp)
            denom += len(a)
            errors += _edit_distance(a, b)
        return errors / denom if denom else float(errors > 0)


def calculate_scorecard(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Build grouped and overall corpus scores from successful prediction records."""
    rows = [r for r in records if r.get("status") == "success"]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("language_group", "other")), []).append(row)

    def metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        refs = [
            str(x.get("normalized_reference", normalize_text(x.get("reference", ""))))
            for x in items
        ]
        hyps = [
            str(x.get("normalized_prediction", normalize_text(x.get("prediction", ""))))
            for x in items
        ]
        duration = sum(float(x.get("audio_duration", 0)) for x in items)
        inference = sum(float(x.get("inference_time", 0)) for x in items)
        rtfs = [float(x.get("rtf", 0)) for x in items]
        return {
            "Samples": len(items),
            "WER": corpus_error_rate(refs, hyps, "word"),
            "CER": corpus_error_rate(refs, hyps, "char"),
            "Mean RTF": sum(rtfs) / len(rtfs) if rtfs else 0.0,
            "Overall RTF": inference / duration if duration else 0.0,
            "Audio Duration (sec)": duration,
            "Inference Time (sec)": inference,
        }

    result = {key: metrics(value) for key, value in groups.items()}
    result["overall"] = metrics(rows)
    return result
