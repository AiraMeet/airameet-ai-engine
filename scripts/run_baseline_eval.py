"""Run or resume the local-only AI-ASR-01 Whisper baseline evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

from airameet_ai.model_development.asr.checkpoint_manager import (
    inspect_checkpoint,
)
from airameet_ai.model_development.asr.config import (
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_DIR,
    WHISPER_MODEL_PATH,
    ASRConfig,
)
from airameet_ai.model_development.asr.evaluation import (
    _software_versions,
    read_manifest,
    run_evaluation,
)
from airameet_ai.model_development.asr.metrics import calculate_scorecard
from airameet_ai.model_development.asr.model_loader import (
    load_whisper,
    validate_model_directory,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-path", type=Path, default=WHISPER_MODEL_PATH)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume existing predictions and skip successful samples",
    )
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument(
        "--yes", action="store_true", help="Confirm destructive force recompute"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.force_recompute and not args.yes:
        parser.error(
            "--force-recompute deletes the current output artifacts; pass --yes to confirm"
        )
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.force_recompute and args.output_dir.exists():
        # Restrict destructive operation to the named output directory.
        shutil.rmtree(args.output_dir)
    if not args.manifest.is_file():
        parser.error(f"Manifest does not exist: {args.manifest}")
    manifest_rows = read_manifest(args.manifest)
    expected_ids = {row["utterance_id"] for row in manifest_rows}
    checkpoint = inspect_checkpoint(args.output_dir, expected_ids)
    if checkpoint["state"] == "corrupted":
        logging.error(
            "Checkpoint is invalid; refusing to overwrite it. %s Use --force-recompute --yes only after backing up artifacts.",
            checkpoint["reason"],
        )
        return 2
    if checkpoint["state"] == "complete":
        metadata = checkpoint.get("metadata") or {}
        if metadata.get("evaluation_source") == "restored":
            logging.info(
                "Using restored historical results; stored hardware describes the original evaluation, not this machine."
            )
        print(json.dumps(checkpoint["scorecard"], ensure_ascii=False, indent=2))
        return 0

    pending_ids = checkpoint["missing_ids"] | checkpoint["failed_ids"]
    if checkpoint["state"] == "partial":
        logging.info(
            "Resuming partial checkpoint: %d successful, %d failed, %d missing IDs",
            len(checkpoint["successful_ids"]),
            len(checkpoint["failed_ids"]),
            len(checkpoint["missing_ids"]),
        )
        logging.info(
            "Checkpoint failed utterance IDs: %s; missing utterance IDs: %s",
            sorted(checkpoint["failed_ids"]),
            sorted(checkpoint["missing_ids"]),
        )
    pending_records = [
        row for row in manifest_rows if row["utterance_id"] in pending_ids
    ]
    _validate_audio_paths(pending_records, args.manifest)
    if checkpoint["state"] == "partial" and not pending_records:
        scorecard = _finalize_predictions_without_inference(
            checkpoint["rows"], manifest_rows, args.output_dir
        )
        print(json.dumps(scorecard, ensure_ascii=False, indent=2))
        return 0
    validate_model_directory(args.model_path)
    processor, model, device = load_whisper(args.model_path, args.device)
    cfg = ASRConfig(model_path=args.model_path)
    resume = checkpoint["state"] == "partial"
    scorecard = run_evaluation(
        args.manifest,
        args.output_dir,
        processor,
        model,
        device,
        cfg,
        resume=resume,
        source="resumed" if resume else "recomputed",
        batch_size=args.batch_size,
    )
    print(json.dumps(scorecard, ensure_ascii=False, indent=2))
    return 0


def _validate_audio_paths(records: list[dict], manifest_path: Path) -> None:
    """Validate pending manifest audio before loading the model."""
    dataset_root = manifest_path.parent.parent
    missing = []
    for record in records:
        path = Path(record["audio_path"])
        if not path.is_absolute():
            path = dataset_root / path
        if not path.is_file():
            missing.append(f"{record['utterance_id']}: {path}")
    if missing:
        raise FileNotFoundError(
            "Manifest references missing audio files:\n" + "\n".join(missing[:20])
        )


def _finalize_predictions_without_inference(
    predictions: list[dict], manifest: list[dict], output_dir: Path
) -> dict:
    """Finish scorecard/metadata after an interruption before final artifacts."""
    from airameet_ai.model_development.asr.config import MODEL_NAME

    cfg = ASRConfig()
    successes = sum(row["status"] == "success" for row in predictions)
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
            "total_samples": len(manifest),
            "successful": successes,
            "failed": len(predictions) - successes,
        },
        "metrics": calculate_scorecard(predictions),
        "hardware": {
            "device": "not_recorded",
            "device_name": "not recorded",
            "precision": "not_recorded",
            "cuda_available": None,
            "peak_allocated_vram_gb": None,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / "baseline_scorecard.json"
    metadata_path = output_dir / "metadata.json"
    if score_path.exists():
        scorecard = json.loads(score_path.read_text(encoding="utf-8"))
    else:
        _write_new_json(score_path, scorecard)
    if not metadata_path.exists():
        _write_new_json(
            metadata_path,
            {
                "task": "AI-ASR-01",
                "task_id": "AI-ASR-01",
                "model": MODEL_NAME,
                "local_model_path": str(cfg.model_path),
                "baseline_configuration": scorecard["decoding"],
                "dataset_split": "test",
                "total_records": len(manifest),
                "successful_records": successes,
                "failed_records": len(predictions) - successes,
                "evaluation_source": "resumed",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "software": _software_versions(),
                "device": scorecard["hardware"],
            },
        )
    return scorecard


def _write_new_json(path: Path, value: dict) -> None:
    """Create a JSON artifact without replacing any existing file."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
