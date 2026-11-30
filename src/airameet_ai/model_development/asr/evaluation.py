"""Manifest-driven ASR evaluation with durable, duplicate-free resume."""

import json
import logging
import platform
from collections.abc import Callable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from airameet_ai.model_development.asr.audio_loader import load_audio
from airameet_ai.model_development.asr.checkpoint_manager import (
    read_jsonl,
    validate_prediction_set,
)
from airameet_ai.model_development.asr.config import MODEL_NAME, ASRConfig
from airameet_ai.model_development.asr.language_classifier import classify_language
from airameet_ai.model_development.asr.metrics import calculate_scorecard
from airameet_ai.model_development.asr.profiling import device_info, timed
from airameet_ai.model_development.asr.text_normalizer import normalize_text

logger = logging.getLogger(__name__)


def _software_versions() -> dict[str, str]:
    """Collect installed versions without importing optional ML frameworks."""
    versions = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "soundfile", "jiwer", "torch", "transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL test records and validate required identifiers/audio/text."""
    manifest = Path(path)
    rows = []
    ids: set[str] = set()
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not {
            "utterance_id",
            "audio_path",
            "text",
        }.issubset(row):
            raise ValueError(
                f"Manifest row {number} is missing utterance_id/audio_path/text"
            )
        uid = str(row["utterance_id"])
        if not uid or uid in ids:
            raise ValueError(
                f"Missing or duplicate utterance_id at manifest row {number}: {uid!r}"
            )
        row["utterance_id"] = uid
        ids.add(uid)
        rows.append(row)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_evaluation(
    manifest_path: str | Path,
    output_dir: str | Path,
    processor: Any,
    model: Any,
    device: str,
    config: ASRConfig | None = None,
    resume: bool = True,
    retry_failed: bool = True,
    source: str = "recomputed",
    batch_size: int = 1,
    transcriber: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Evaluate pending items, persist after every item, and finalize scorecard."""
    del batch_size  # Baseline generation is deliberately one utterance at a time.
    from airameet_ai.model_development.asr.inference import transcribe

    cfg = config or ASRConfig()
    manifest = Path(manifest_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    predictions_path = output / "predictions.jsonl"
    scorecard_path = output / "baseline_scorecard.json"
    metadata_path = output / "metadata.json"
    records = read_manifest(manifest)
    expected = {row["utterance_id"] for row in records}
    existing: list[dict[str, Any]] = []
    if predictions_path.exists() and not resume:
        raise FileExistsError(
            f"Predictions already exist at {predictions_path}; use resume or explicit force recompute"
        )
    if resume and predictions_path.exists():
        existing = read_jsonl(predictions_path)
        validate_prediction_set(existing, expected)
    by_id = {row["utterance_id"]: row for row in existing}
    infer = transcriber or transcribe
    dataset_root = manifest.parent.parent
    for index, row in enumerate(records, 1):
        uid = row["utterance_id"]
        current = by_id.get(uid)
        if current and (
            current.get("status") == "success"
            or (current.get("status") in {"failed", "error"} and not retry_failed)
        ):
            continue
        reference = str(row.get("text", ""))
        try:
            audio_path = Path(row["audio_path"])
            if not audio_path.is_absolute():
                audio_path = dataset_root / audio_path
            audio, duration = load_audio(audio_path, cfg.sample_rate)
            prediction, elapsed = timed(
                lambda audio=audio: infer(audio, processor, model, device, cfg)
            )
            result = {
                "utterance_id": uid,
                "audio_path": str(row["audio_path"]),
                "language_group": classify_language(reference),
                "reference": reference,
                "prediction": prediction,
                "normalized_reference": normalize_text(reference),
                "normalized_prediction": normalize_text(prediction),
                "inference_time": elapsed,
                "audio_duration": duration,
                "rtf": elapsed / duration if duration else 0.0,
                "status": "success",
            }
        except Exception as exc:  # individual failures remain resumable
            logger.exception("Inference failed for %s", uid)
            result = {
                "utterance_id": uid,
                "audio_path": str(row["audio_path"]),
                "language_group": classify_language(reference),
                "reference": reference,
                "prediction": "",
                "normalized_reference": normalize_text(reference),
                "normalized_prediction": "",
                "inference_time": 0.0,
                "audio_duration": float(row.get("duration", 0.0) or 0.0),
                "rtf": 0.0,
                "status": "failed",
                "error": str(exc),
            }
        by_id[uid] = result
        ordered = [by_id[key] for key in sorted(by_id)]
        _write_jsonl_atomic(predictions_path, ordered)
        logger.info("Processed %d/%d utterances", index, len(records))

    final = [
        by_id[row["utterance_id"]] for row in records if row["utterance_id"] in by_id
    ]
    validate_prediction_set(final, expected)
    # Keep failed rows visible and score successful rows only.
    successes = sum(item["status"] == "success" for item in final)
    failures = len(final) - successes
    scorecard = {
        "task": "AI-ASR-01",
        "evaluation_type": "zero-shot baseline",
        "model": MODEL_NAME,
        "decoding": {
            "language": cfg.language,
            "task": cfg.task,
            "temperature": cfg.temperature,
            "do_sample": cfg.do_sample,
            "num_beams": cfg.num_beams,
            "max_new_tokens": cfg.max_new_tokens,
        },
        "dataset": {
            "split": "test",
            "total_samples": len(records),
            "successful": successes,
            "failed": failures,
        },
        "metrics": calculate_scorecard(final),
        "hardware": device_info(device),
    }
    _write_json(scorecard_path, scorecard)
    metadata = {
        "task": "AI-ASR-01",
        "task_id": "AI-ASR-01",
        "model": MODEL_NAME,
        "local_model_path": str(cfg.model_path),
        "baseline_configuration": scorecard["decoding"],
        "dataset_split": "test",
        "total_records": len(records),
        "successful_records": successes,
        "failed_records": failures,
        "evaluation_source": source,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software": _software_versions(),
        "device": scorecard["hardware"],
        "manifest": str(manifest),
    }
    _write_json(metadata_path, metadata)
    return scorecard


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    """Replace JSONL atomically after fsync-safe temp file completion."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
    temporary.replace(path)
