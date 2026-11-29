"""Validation, recovery and safe persistence for AI-ASR-01 artifacts."""

import json
import logging
import zipfile
from pathlib import Path
from typing import Any

from airameet_ai.model_development.asr.config import (
    DEFAULT_BACKUP_PATH,
    EXPECTED_RECORDS,
)

logger = logging.getLogger(__name__)
PREDICTION_FIELDS = {"utterance_id", "prediction", "reference", "status"}


class ArtifactError(ValueError):
    """Raised when prediction or scorecard artifacts are invalid."""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL and reject malformed rows, missing fields and duplicate IDs."""
    source = Path(path)
    rows: list[dict[str, Any]] = []
    ids: set[str] = set()
    try:
        for number, line in enumerate(
            source.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not PREDICTION_FIELDS.issubset(row):
                raise ArtifactError(f"Invalid prediction schema at {source}:{number}")
            uid = row["utterance_id"]
            if not isinstance(uid, str) or not uid:
                raise ArtifactError(f"Invalid utterance_id at {source}:{number}")
            if not isinstance(row["prediction"], str) or not isinstance(
                row["reference"], str
            ):
                raise ArtifactError(
                    f"Prediction/reference must be strings at {source}:{number}"
                )
            if uid in ids:
                raise ArtifactError(f"Duplicate utterance_id {uid!r} in {source}")
            if not isinstance(row["status"], str) or row["status"] not in {
                "success",
                "failed",
                "error",
            }:
                raise ArtifactError(f"Invalid status at {source}:{number}")
            ids.add(uid)
            rows.append(row)
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Could not read JSONL {source}: {exc}") from exc
    return rows


def validate_scorecard(path: str | Path) -> dict[str, Any]:
    """Validate the minimal scorecard schema and counts."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Invalid scorecard {path}: {exc}") from exc
    required = {"task", "model", "decoding", "dataset", "metrics"}
    if not isinstance(data, dict) or not required.issubset(data):
        raise ArtifactError(f"Scorecard is missing required keys: {sorted(required)}")
    dataset = data["dataset"]
    if not isinstance(dataset, dict) or not isinstance(
        dataset.get("total_samples"), int
    ):
        raise ArtifactError("Scorecard dataset counts are invalid")
    if (
        dataset.get("successful", 0) + dataset.get("failed", 0)
        != dataset["total_samples"]
    ):
        raise ArtifactError("Scorecard successful and failed counts do not match total")
    return data


def validate_prediction_set(
    rows: list[dict[str, Any]], expected_ids: set[str] | None = None
) -> None:
    """Check unique schema-valid records and, optionally, exact manifest coverage."""
    ids = [str(row["utterance_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ArtifactError("Prediction records contain duplicate utterance IDs")
    if expected_ids is not None and set(ids) - expected_ids:
        raise ArtifactError("Prediction records contain IDs absent from the manifest")


def inspect_checkpoint(
    output_dir: str | Path, expected_ids: set[str]
) -> dict[str, Any]:
    """Classify existing output as missing, complete, partial, or corrupted."""
    directory = Path(output_dir)
    predictions_path = directory / "predictions.jsonl"
    scorecard_path = directory / "baseline_scorecard.json"
    metadata_path = directory / "metadata.json"
    existing = [
        path
        for path in (predictions_path, scorecard_path, metadata_path)
        if path.exists()
    ]
    if not existing:
        return {
            "state": "missing",
            "rows": [],
            "successful_ids": set(),
            "failed_ids": set(),
            "missing_ids": set(expected_ids),
        }
    if not predictions_path.is_file():
        return _corrupted(
            "Checkpoint metadata or scorecard exists without predictions.jsonl"
        )

    try:
        rows = read_jsonl(predictions_path)
        validate_prediction_set(rows, expected_ids)
        score: dict[str, Any] | None = None
        if scorecard_path.exists():
            if not scorecard_path.is_file():
                raise ArtifactError(
                    f"Scorecard is not a regular file: {scorecard_path}"
                )
            score = validate_scorecard(scorecard_path)
            _validate_score_data(score)
            if score.get("task") != "AI-ASR-01":
                raise ArtifactError("Scorecard task is not AI-ASR-01")
            if score["dataset"]["total_samples"] != len(expected_ids):
                raise ArtifactError("Scorecard record count does not match manifest")
            _validate_partial_counts(rows, score)
        if metadata_path.exists():
            if not metadata_path.is_file():
                raise ArtifactError(f"Metadata is not a regular file: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict) or metadata.get("task") != "AI-ASR-01":
                raise ArtifactError("Metadata is invalid or belongs to another task")

        successful_ids = {
            row["utterance_id"] for row in rows if row["status"] == "success"
        }
        failed_ids = {row["utterance_id"] for row in rows if row["status"] != "success"}
        missing_ids = expected_ids - successful_ids - failed_ids
        is_complete = (
            score is not None
            and metadata_path.is_file()
            and len(rows) == len(expected_ids)
            and not failed_ids
            and not missing_ids
        )
        return {
            "state": "complete" if is_complete else "partial",
            "rows": rows,
            "scorecard": score,
            "metadata": metadata if metadata_path.exists() else None,
            "successful_ids": successful_ids,
            "failed_ids": failed_ids,
            "missing_ids": missing_ids,
        }
    except (ArtifactError, OSError, json.JSONDecodeError) as exc:
        return _corrupted(str(exc))


def _validate_partial_counts(rows: list[dict[str, Any]], score: dict[str, Any]) -> None:
    dataset = score["dataset"]
    successes = sum(row["status"] == "success" for row in rows)
    failures = len(rows) - successes
    if len(rows) > dataset["total_samples"]:
        raise ArtifactError("Prediction count exceeds scorecard total")
    if (
        len(rows) == dataset["total_samples"]
        and successes == len(rows)
        and (successes != dataset["successful"] or failures != dataset["failed"])
    ):
        raise ArtifactError("Complete prediction counts do not match scorecard")


def _corrupted(reason: str) -> dict[str, Any]:
    return {
        "state": "corrupted",
        "reason": reason,
        "rows": [],
        "successful_ids": set(),
        "failed_ids": set(),
        "missing_ids": set(),
    }


def _artifact_pair(directory: Path) -> tuple[Path, Path]:
    return directory / "predictions.jsonl", directory / "baseline_scorecard.json"


def inspect_backup(backup_dir: str | Path = DEFAULT_BACKUP_PATH) -> dict[str, Any]:
    """Find and validate extracted backup files or the expected ZIP archive."""
    base = Path(backup_dir)
    if not base.is_dir():
        return {
            "valid": False,
            "reason": f"Backup directory missing: {base}",
            "rows": [],
        }
    extracted = _artifact_pair(base)
    zip_path = base / "AI_ASR_01_Baseline_Backup.zip"
    source: str | Path | None = None
    if all(p.is_file() for p in extracted):
        source = base
    elif zip_path.is_file():
        source = zip_path
    else:
        absent = [p.name for p in extracted if not p.is_file()]
        return {
            "valid": False,
            "reason": f"Missing backup artifacts: {', '.join(absent)}; archive absent: {zip_path.name}",
            "rows": [],
        }
    try:
        if isinstance(source, Path) and source.suffix == ".zip":
            with zipfile.ZipFile(source) as archive:
                names = set(archive.namelist())
                pred_name = next(
                    (n for n in names if n.endswith("predictions.jsonl")), None
                )
                score_name = next(
                    (n for n in names if n.endswith("baseline_scorecard.json")), None
                )
                if not pred_name or not score_name:
                    raise ArtifactError(
                        "ZIP is missing predictions.jsonl or baseline_scorecard.json"
                    )
                rows = _parse_jsonl_text(archive.read(pred_name).decode("utf-8"))
                score = json.loads(archive.read(score_name).decode("utf-8"))
        else:
            pred, score_path = _artifact_pair(Path(source))
            rows = read_jsonl(pred)
            score = validate_scorecard(score_path)
        _validate_records_scorecard(rows, score)
        return {
            "valid": True,
            "reason": "validated",
            "rows": rows,
            "scorecard": score,
            "source": str(source),
        }
    except (
        ArtifactError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
        KeyError,
    ) as exc:
        return {"valid": False, "reason": str(exc), "rows": [], "source": str(source)}


def _parse_jsonl_text(text: str) -> list[dict[str, Any]]:
    rows = []
    ids: set[str] = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not PREDICTION_FIELDS.issubset(row):
            raise ArtifactError(f"Invalid prediction schema at archive line {number}")
        if not isinstance(row["prediction"], str) or not isinstance(
            row["reference"], str
        ):
            raise ArtifactError(
                f"Prediction/reference must be strings at archive line {number}"
            )
        uid = row["utterance_id"]
        if not isinstance(uid, str) or not uid:
            raise ArtifactError(f"Invalid utterance_id at archive line {number}")
        if uid in ids:
            raise ArtifactError(f"Duplicate utterance_id at archive line {number}")
        if not isinstance(row["status"], str) or row["status"] not in {
            "success",
            "failed",
            "error",
        }:
            raise ArtifactError(f"Invalid status at archive line {number}")
        ids.add(uid)
        rows.append(row)
    return rows


def _validate_records_scorecard(
    rows: list[dict[str, Any]], score: dict[str, Any]
) -> None:
    _validate_score_data(score)
    dataset = score["dataset"]
    successes = sum(row["status"] == "success" for row in rows)
    failures = len(rows) - successes
    if len(rows) > dataset["total_samples"]:
        raise ArtifactError("Prediction count exceeds scorecard dataset count")
    if (
        len(rows) == dataset["total_samples"]
        and successes == len(rows)
        and (successes != dataset["successful"] or failures != dataset["failed"])
    ):
        raise ArtifactError(
            "Complete prediction counts do not match scorecard dataset counts"
        )
    if score.get("task") != "AI-ASR-01":
        raise ArtifactError("Scorecard task is not AI-ASR-01")


def _validate_score_data(score: Any) -> None:
    required = {"task", "model", "decoding", "dataset", "metrics"}
    if not isinstance(score, dict) or not required.issubset(score):
        raise ArtifactError("Scorecard is missing required keys")
    if not isinstance(score["decoding"], dict) or not isinstance(
        score["metrics"], dict
    ):
        raise ArtifactError("Scorecard decoding or metrics section is invalid")
    if not isinstance(score["model"], str):
        raise ArtifactError("Scorecard model name is invalid")
    data = score["dataset"]
    if not isinstance(data, dict) or any(
        not isinstance(data.get(key), int)
        for key in ("total_samples", "successful", "failed")
    ):
        raise ArtifactError("Scorecard dataset counts are invalid")
    if data["successful"] + data["failed"] != data["total_samples"]:
        raise ArtifactError("Scorecard successful and failed counts do not match total")


def restore_backup(
    backup_dir: str | Path = DEFAULT_BACKUP_PATH, output_dir: str | Path | None = None
) -> dict[str, Any]:
    """Restore valid artifacts without replacing existing checkpoint files."""
    result = inspect_backup(backup_dir)
    if not result["valid"]:
        return result
    base = Path(backup_dir)
    destination = (
        Path(output_dir)
        if output_dir
        else Path(__file__).resolve().parents[4] / "checkpoints/ai_asr_01"
    )
    destination.mkdir(parents=True, exist_ok=True)
    src_is_zip = Path(result["source"]).suffix == ".zip"
    if src_is_zip:
        with zipfile.ZipFile(result["source"]) as archive:
            names = archive.namelist()
            pred_name = next(n for n in names if n.endswith("predictions.jsonl"))
            score_name = next(n for n in names if n.endswith("baseline_scorecard.json"))
            contents = {
                "predictions.jsonl": archive.read(pred_name),
                "baseline_scorecard.json": archive.read(score_name),
            }
    else:
        contents = {
            name: (base / name).read_bytes()
            for name in ("predictions.jsonl", "baseline_scorecard.json")
        }
    for name, content in contents.items():
        target = destination / name
        if target.exists():
            if target.read_bytes() != content:
                raise FileExistsError(
                    f"Refusing to overwrite different checkpoint artifact: {target}"
                )
        else:
            with target.open("xb") as handle:
                handle.write(content)
    rows = result["rows"]
    return {
        **result,
        "restored_to": str(destination),
        "total": len(rows),
        "successful": sum(x["status"] == "success" for x in rows),
        "failed": sum(x["status"] == "failed" for x in rows),
        "missing_expected": max(0, EXPECTED_RECORDS - len(rows)),
    }
