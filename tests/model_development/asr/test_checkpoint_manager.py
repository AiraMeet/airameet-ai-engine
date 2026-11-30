import json
import zipfile

import pytest

from airameet_ai.model_development.asr.checkpoint_manager import (
    ArtifactError,
    inspect_backup,
    inspect_checkpoint,
    read_jsonl,
    restore_backup,
)


def _make_backup(path, rows):
    path.mkdir()
    (path / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    score = {
        "task": "AI-ASR-01",
        "model": "openai/whisper-medium",
        "decoding": {},
        "dataset": {
            "split": "test",
            "total_samples": len(rows),
            "successful": sum(r["status"] == "success" for r in rows),
            "failed": sum(r["status"] == "failed" for r in rows),
        },
        "metrics": {},
    }
    (path / "baseline_scorecard.json").write_text(json.dumps(score))


def test_restore_preserves_bytes_and_refuses_overwrite(tmp_path):
    backup = tmp_path / "backup"
    row = {
        "utterance_id": "u1",
        "prediction": "x",
        "reference": "x",
        "status": "success",
    }
    _make_backup(backup, [row])
    out = tmp_path / "out"
    result = restore_backup(backup, out)
    assert result["successful"] == 1
    assert (out / "predictions.jsonl").read_bytes() == (
        backup / "predictions.jsonl"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        (out / "predictions.jsonl").write_text("different")
        restore_backup(backup, out)


def test_partial_backup_and_duplicate_jsonl(tmp_path):
    backup = tmp_path / "partial"
    backup.mkdir()
    with zipfile.ZipFile(backup / "AI_ASR_01_Baseline_Backup.zip", "w") as z:
        z.writestr("folder/predictions.jsonl", "bad")
    assert not inspect_backup(backup)["valid"]
    file = tmp_path / "duplicate.jsonl"
    row = {
        "utterance_id": "u",
        "prediction": "x",
        "reference": "x",
        "status": "success",
    }
    file.write_text(json.dumps(row) + "\n" + json.dumps(row))
    with pytest.raises(ArtifactError, match="Duplicate"):
        read_jsonl(file)


def test_notebook_error_status_is_a_retryable_failure(tmp_path):
    file = tmp_path / "errors.jsonl"
    row = {"utterance_id": "u", "prediction": "", "reference": "x", "status": "error"}
    file.write_text(json.dumps(row) + "\n")
    assert read_jsonl(file)[0]["status"] == "error"


def test_missing_backup_and_missing_artifacts_are_reported(tmp_path):
    assert not inspect_backup(tmp_path / "absent")["valid"]
    directory = tmp_path / "incomplete"
    directory.mkdir()
    (directory / "predictions.jsonl").write_text("")
    result = inspect_backup(directory)
    assert not result["valid"]
    assert "baseline_scorecard.json" in result["reason"]


def test_valid_zip_backup_restores_and_bad_json_is_invalid(tmp_path):
    source = tmp_path / "source"
    row = {
        "utterance_id": "z",
        "prediction": "p",
        "reference": "r",
        "status": "success",
    }
    _make_backup(source, [row])
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    archive_path = archive_dir / "AI_ASR_01_Baseline_Backup.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(source / "predictions.jsonl", "predictions.jsonl")
        archive.write(source / "baseline_scorecard.json", "baseline_scorecard.json")
    restored = restore_backup(archive_dir, tmp_path / "zip_out")
    assert restored["valid"] and restored["total"] == 1

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "predictions.jsonl").write_text("{bad json}\n")
    (broken / "baseline_scorecard.json").write_text("{}")
    assert not inspect_backup(broken)["valid"]


def test_checkpoint_states_complete_partial_missing_and_corrupt(tmp_path):
    ids = {"a", "b", "c"}
    output = tmp_path / "checkpoints"
    assert inspect_checkpoint(output, ids)["state"] == "missing"

    output.mkdir()
    rows = [
        {"utterance_id": "a", "prediction": "A", "reference": "A", "status": "success"},
        {"utterance_id": "b", "prediction": "", "reference": "B", "status": "error"},
    ]
    (output / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    partial = inspect_checkpoint(output, ids)
    assert partial["state"] == "partial"
    assert partial["successful_ids"] == {"a"}
    assert partial["failed_ids"] == {"b"}
    assert partial["missing_ids"] == {"c"}

    score = {
        "task": "AI-ASR-01",
        "model": "openai/whisper-medium",
        "decoding": {},
        "dataset": {"total_samples": 3, "successful": 2, "failed": 1},
        "metrics": {},
    }
    (output / "baseline_scorecard.json").write_text(json.dumps(score))
    (output / "metadata.json").write_text(json.dumps({"task": "AI-ASR-01"}))
    complete = inspect_checkpoint(output, {"a", "b"})
    assert complete["state"] == "corrupted"  # scorecard disagrees with the manifest

    score["dataset"] = {"total_samples": 2, "successful": 1, "failed": 1}
    (output / "baseline_scorecard.json").write_text(json.dumps(score))
    assert inspect_checkpoint(output, {"a", "b"})["state"] == "partial"
    (output / "predictions.jsonl").write_text("{broken json}\n")
    assert inspect_checkpoint(output, {"a", "b"})["state"] == "corrupted"
