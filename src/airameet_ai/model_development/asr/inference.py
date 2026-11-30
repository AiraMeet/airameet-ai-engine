"""Greedy Whisper transcription using the fixed AI-ASR-01 decoding settings."""

from typing import Any

import numpy as np

from airameet_ai.model_development.asr.config import ASRConfig


def transcribe(
    audio: np.ndarray,
    processor: Any,
    model: Any,
    device: str,
    config: ASRConfig | None = None,
) -> str:
    """Transcribe one waveform while preserving baseline generation settings."""
    import torch

    cfg = config or ASRConfig()
    inputs = processor(audio, sampling_rate=cfg.sample_rate, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    model_dtype = getattr(model, "dtype", None)
    if model_dtype is not None and "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(dtype=model_dtype)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            language=cfg.language,
            task=cfg.task,
            temperature=cfg.temperature,
            do_sample=cfg.do_sample,
            num_beams=cfg.num_beams,
            max_new_tokens=cfg.max_new_tokens,
        )
    return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
