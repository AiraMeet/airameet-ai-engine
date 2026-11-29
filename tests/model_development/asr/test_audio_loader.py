import numpy as np
import pytest
import soundfile as sf

from airameet_ai.model_development.asr.audio_loader import AudioLoadError, load_audio


def test_mono_float32_and_duration(tmp_path):
    path = tmp_path / "mono.wav"
    sf.write(path, np.zeros(8000, dtype=np.float32), 8000)
    audio, duration = load_audio(path)
    assert audio.dtype == np.float32 and len(audio) == 16000
    assert duration == pytest.approx(1.0)


def test_stereo_to_mono(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack((np.ones(1600), np.zeros(1600))), 16000)
    audio, _ = load_audio(path)
    assert audio.ndim == 1 and np.allclose(audio, 0.49998474)


def test_missing_and_corrupt(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "missing.wav")
    broken = tmp_path / "broken.wav"
    broken.write_text("not audio")
    with pytest.raises(AudioLoadError):
        load_audio(broken)
