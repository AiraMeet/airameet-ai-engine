"""Small device and per-sample timing helpers."""

import time
from dataclasses import dataclass
from typing import Any

from airameet_ai.model_development.asr.hardware import detect_hardware


@dataclass
class InferenceProfile:
    """Timing information for a single inference."""

    inference_time: float
    audio_duration: float

    @property
    def rtf(self) -> float:
        """Return wall time divided by audio duration."""
        return self.inference_time / self.audio_duration if self.audio_duration else 0.0


def device_info(device: str, model: Any | None = None) -> dict[str, object]:
    """Report the selected hardware and safe peak-memory values after inference."""
    if device == "cpu":
        return detect_hardware("cpu").as_dict() | {
            "peak_allocated_vram_gb": None,
            "peak_reserved_vram_gb": None,
        }
    try:
        import torch
    except ImportError as exc:
        return {
            "device": "cpu",
            "device_name": "CPU",
            "precision": "float32",
            "cuda_available": False,
            "peak_allocated_vram_gb": None,
            "peak_reserved_vram_gb": None,
            "profiling_error": str(exc),
        }
    hardware = detect_hardware(device, torch_module=torch)
    info = hardware.as_dict()
    dtype = getattr(model, "dtype", None)
    if dtype is not None:
        info["precision"] = str(dtype).removeprefix("torch.")
    if hardware.device == "cuda":
        try:
            info["peak_allocated_vram_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        except Exception as exc:
            info["peak_allocated_vram_gb"] = None
            info["memory_profiling_error"] = str(exc)
        try:
            info["peak_reserved_vram_gb"] = torch.cuda.max_memory_reserved() / 1024**3
        except Exception as exc:
            info["peak_reserved_vram_gb"] = None
            info.setdefault("memory_profiling_error", str(exc))
    else:
        info["peak_allocated_vram_gb"] = None
        info["peak_reserved_vram_gb"] = None
    return info


def timed(callable_):
    """Call callable and return (result, elapsed seconds)."""
    start = time.perf_counter()
    result = callable_()
    return result, time.perf_counter() - start
