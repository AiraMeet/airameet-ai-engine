"""Automatic, failure-tolerant device and precision selection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HardwareConfig:
    """Selected execution device and the properties used for model loading."""

    device: str
    device_name: str
    cuda_available: bool
    precision: str
    torch_dtype: Any
    total_gpu_memory_gb: float | None = None
    fallback_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-safe device properties without tensor dtype objects."""
        values: dict[str, Any] = {
            "device": self.device,
            "device_name": self.device_name,
            "precision": self.precision,
            "cuda_available": self.cuda_available,
            "peak_allocated_vram_gb": None,
        }
        if self.total_gpu_memory_gb is not None:
            values["total_gpu_memory_gb"] = self.total_gpu_memory_gb
        if self.fallback_reason:
            values["fallback_reason"] = self.fallback_reason
        return values


def detect_hardware(
    device: str = "auto", torch_module: Any | None = None
) -> HardwareConfig:
    """Select usable CUDA or CPU, falling back safely on detection/init errors.

    An explicit CPU override never touches CUDA APIs. An explicit CUDA request is
    best effort and falls back to CPU when CUDA cannot be initialized.
    """
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if device == "cpu":
        return _cpu_config(torch_module)

    torch = torch_module
    try:
        if torch is None:
            import torch as imported_torch

            torch = imported_torch
        if not torch.cuda.is_available():
            return _cpu_config(torch)
        # is_available() can be true before the CUDA context itself is usable.
        torch.cuda.init()
        name = torch.cuda.get_device_name(0)
        properties = torch.cuda.get_device_properties(0)
        memory = getattr(properties, "total_memory", None)
        return HardwareConfig(
            device="cuda",
            device_name=str(name),
            cuda_available=True,
            precision="float16",
            torch_dtype=torch.float16,
            total_gpu_memory_gb=(
                float(memory) / 1024**3 if memory is not None else None
            ),
        )
    except Exception as exc:
        logger.warning(
            "CUDA detection or initialization failed; falling back to CPU: %s", exc
        )
        return _cpu_config(torch, fallback_reason=str(exc))


def _cpu_config(
    torch_module: Any | None, fallback_reason: str | None = None
) -> HardwareConfig:
    """Build CPU settings without probing or initializing CUDA."""
    dtype = getattr(torch_module, "float32", "float32")
    return HardwareConfig(
        device="cpu",
        device_name="CPU",
        cuda_available=False,
        precision="float32",
        torch_dtype=dtype,
        fallback_reason=fallback_reason,
    )
