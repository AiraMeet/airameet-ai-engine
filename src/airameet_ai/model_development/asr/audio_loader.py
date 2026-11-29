"""Audio loading, mono conversion and resampling for Whisper inputs."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


class AudioLoadError(ValueError):
    """Raised when audio cannot be read or converted safely."""


def load_audio(path: str | Path, sample_rate: int = 16000) -> tuple[np.ndarray, float]:
    """Read audio as mono float32 at sample_rate and return samples and seconds."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
    try:
        samples, source_rate = sf.read(audio_path, dtype="float32", always_2d=True)
        if samples.size == 0 or source_rate <= 0:
            raise ValueError("empty audio or invalid sample rate")
        mono = samples.mean(axis=1, dtype=np.float32)
        if source_rate != sample_rate:
            from math import gcd

            divisor = gcd(int(source_rate), int(sample_rate))
            mono = resample_poly(mono, sample_rate // divisor, source_rate // divisor)
        result = np.asarray(mono, dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("audio contains non-finite samples")
        return result, len(result) / sample_rate
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioLoadError(f"Could not load audio {audio_path}: {exc}") from exc
