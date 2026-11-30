"""Validate and restore existing AI-ASR-01 baseline artifacts without inference."""

from __future__ import annotations

import argparse
import json
import logging
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from airameet_ai.model_development.asr.checkpoint_manager import (
    inspect_backup,
    restore_backup,
)
from airameet_ai.model_development.asr.config import (
    DEFAULT_BACKUP_PATH,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_DIR,
    EXPECTED_RECORDS,
    MODEL_NAME,
    ASRConfig,
)
from airameet_ai.model_development.asr.evaluation import read_manifest


def _software_versions() -> dict[str, str]:
    """Record installed relevant versions without importing the model stack."""
    versions = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "soundfile", "jiwer", "torch", "transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    inspected = inspect_backup(args.backup)
    if not inspected["valid"]:
        print(
            json.dumps(
                {"valid": False, "reason": inspected["reason"], "rerun_required": True},
                indent=2,
            )
        )
        return 2
    restored = restore_backup(args.backup, args.output_dir)
    score = restored["scorecard"]
    metadata_path = args.output_dir / "metadata.json"
    metadata = {
        "task": "AI-ASR-01",
        "task_id": "AI-ASR-01",
        "model": MODEL_NAME,
        "local_model_path": str(ASRConfig().model_path),
        "baseline_configuration": score["decoding"],
        "dataset_split": score["dataset"].get("split", "test"),
        "total_records": restored["total"],
        "successful_records": restored["successful"],
        "failed_records": restored["failed"],
        "evaluation_source": "restored",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software": _software_versions(),
        "historical_hardware": {
            **score.get("hardware", {}),
            "cuda_available": bool(score.get("hardware", {}).get("gpu")),
            "device_name": score.get("hardware", {}).get("gpu", "unknown"),
            "peak_allocated_vram_gb": score.get("hardware", {}).get(
                "peak_allocated_vram_gb"
            ),
            "peak_reserved_vram_gb": None,
        },
        "backup_source": restored["source"],
    }
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old.get("evaluation_source") != "restored":
            raise FileExistsError(
                f"Refusing to replace non-restored metadata: {metadata_path}"
            )
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest_ids = (
        {row["utterance_id"] for row in read_manifest(DEFAULT_MANIFEST)}
        if DEFAULT_MANIFEST.is_file()
        else set()
    )
    successful_ids = {
        row["utterance_id"] for row in restored["rows"] if row["status"] == "success"
    }
    missing_ids = sorted(manifest_ids - successful_ids) if manifest_ids else []
    missing = max(0, EXPECTED_RECORDS - restored["successful"])
    print(
        json.dumps(
            {
                "valid": True,
                "restored_to": restored["restored_to"],
                "total": restored["total"],
                "successful": restored["successful"],
                "failed": restored["failed"],
                "missing_expected": missing,
                "missing_or_failed_utterance_ids": missing_ids,
                "rerun_required": bool(missing_ids) or restored["failed"] > 0,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
