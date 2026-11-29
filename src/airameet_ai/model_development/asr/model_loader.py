"""Strict local-only loading of Whisper Medium."""

import logging
import os
from pathlib import Path
from typing import Any

from airameet_ai.model_development.asr.config import (
    MODEL_NAME,
    PROJECT_ROOT,
    WHISPER_CACHE_DIR,
    WHISPER_MODEL_PATH,
)
from airameet_ai.model_development.asr.hardware import HardwareConfig, detect_hardware

logger = logging.getLogger(__name__)

REQUIRED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def validate_model_directory(model_path: str | Path = WHISPER_MODEL_PATH) -> Path:
    """Require a complete local model directory."""
    path = Path(model_path).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Local Whisper model directory is missing: {path}")
    missing = [name for name in REQUIRED_MODEL_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Local Whisper model is incomplete at {path}; missing files: {', '.join(missing)}"
        )
    return path


def discover_model_directory(
    model_path: str | Path = WHISPER_MODEL_PATH,
    cache_dir: str | Path | None = None,
) -> Path:
    """Reuse configured local/cache model or download a resumable HF snapshot.

    Search order is the configured model path, standard Hugging Face cache
    snapshots, then a persistent cache download. Incomplete directories are
    never loaded or replaced.
    """
    configured = Path(model_path).expanduser()
    try:
        local_path = validate_model_directory(configured)
        logger.info("Using configured local Whisper model: %s", local_path)
        return local_path
    except FileNotFoundError as local_error:
        logger.info("Configured Whisper directory is unavailable: %s", local_error)

    for root in _cache_roots(cache_dir):
        snapshots = root / "models--openai--whisper-medium" / "snapshots"
        if not snapshots.is_dir():
            continue
        candidates = sorted(
            (path for path in snapshots.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for candidate in candidates:
            try:
                cached_path = validate_model_directory(candidate)
                logger.info("Reusing cached Whisper model snapshot: %s", cached_path)
                return cached_path
            except FileNotFoundError:
                logger.debug("Ignoring incomplete Hugging Face snapshot: %s", candidate)

    persistent_cache = _persistent_cache_dir(cache_dir)
    try:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            repo_id=MODEL_NAME,
            cache_dir=str(persistent_cache),
        )
        downloaded_path = validate_model_directory(snapshot)
        logger.info(
            "Downloaded and validated Whisper model snapshot: %s", downloaded_path
        )
        return downloaded_path
    except Exception as exc:
        raise RuntimeError(
            f"Could not find a complete local or cached {MODEL_NAME} model, and its "
            f"download failed. Check internet access or configure "
            "AIRAMEET_WHISPER_MODEL_PATH/AIRAMEET_HF_CACHE_DIR. "
            f"Cache: {persistent_cache}. Details: {exc}"
        ) from exc


def _cache_roots(cache_dir: str | Path | None) -> list[Path]:
    """Return candidate HF cache roots, newest configuration first."""
    candidates = [
        Path(cache_dir).expanduser() if cache_dir else WHISPER_CACHE_DIR,
        Path(os.environ["TRANSFORMERS_CACHE"]).expanduser()
        if os.environ.get("TRANSFORMERS_CACHE")
        else None,
        Path(os.environ["HF_HOME"]).expanduser() / "hub"
        if os.environ.get("HF_HOME")
        else None,
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    unique: list[Path] = []
    for candidate in candidates:
        if candidate is not None and candidate not in unique:
            unique.append(candidate)
    return unique


def _persistent_cache_dir(cache_dir: str | Path | None) -> Path:
    """Resolve a persistent Hugging Face cache and keep it outside the repo."""
    path = Path(cache_dir).expanduser() if cache_dir else WHISPER_CACHE_DIR
    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        return resolved
    raise ValueError(
        f"Hugging Face model cache must be outside the repository: {resolved}"
    )


def load_whisper(
    model_path: str | Path = WHISPER_MODEL_PATH, device: str = "auto"
) -> tuple[Any, Any, str]:
    """Discover and load Whisper weights using automatic hardware selection."""
    path = discover_model_directory(model_path)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for Whisper inference; install the project with `.[asr]`."
        ) from exc
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    hardware = detect_hardware(device, torch_module=torch)
    processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
    try:
        model = _load_model(WhisperForConditionalGeneration, path, hardware)
    except Exception as exc:
        if hardware.device != "cuda":
            raise RuntimeError(
                f"Could not load local Whisper model from {path} on CPU: {exc}"
            ) from exc
        logger.warning("CUDA model load failed; retrying local weights on CPU: %s", exc)
        hardware = detect_hardware("cpu", torch_module=torch)
        model = _load_model(WhisperForConditionalGeneration, path, hardware)
    return processor, model, hardware.device


def _load_model(model_class: Any, path: Path, hardware: HardwareConfig) -> Any:
    """Load weights strictly from the local directory and set the device."""
    model = model_class.from_pretrained(
        str(path), local_files_only=True, torch_dtype=hardware.torch_dtype
    )
    model.to(hardware.device)
    model.eval()
    return model
