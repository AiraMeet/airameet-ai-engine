from pathlib import Path

from airameet_ai.model_development.asr.config import (
    DEFAULT_MANIFEST,
    WHISPER_MODEL_PATH,
    ASRConfig,
)


def test_baseline_defaults():
    config = ASRConfig()
    assert config.model_path == WHISPER_MODEL_PATH
    assert (config.language, config.task, config.temperature) == (
        "ar",
        "transcribe",
        0.0,
    )
    assert (
        config.do_sample,
        config.num_beams,
        config.max_new_tokens,
        config.sample_rate,
    ) == (False, 1, 225, 16000)
    assert isinstance(DEFAULT_MANIFEST, Path)
