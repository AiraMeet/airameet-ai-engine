"""Configuration for the AI-ASR-01 Whisper baseline."""

import os
from dataclasses import dataclass
from pathlib import Path

WHISPER_MODEL_PATH = Path(
    os.environ.get(
        "AIRAMEET_WHISPER_MODEL_PATH",
        "/home/abdelrahmanelhelbawy/models/whisper-medium",
    )
).expanduser()
WHISPER_CACHE_DIR = Path(
    os.environ.get(
        "AIRAMEET_HF_CACHE_DIR",
        os.environ.get(
            "HF_HUB_CACHE",
            str(
                Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
                / "hub"
            ),
        ),
    )
).expanduser()
DEFAULT_BACKUP_PATH = Path(
    "/home/abdelrahmanelhelbawy/Downloads/AI_ASR_01_Baseline_Backup"
)
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MANIFEST = PROJECT_ROOT / "data/asr-dataset/manifests/test.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "checkpoints/ai_asr_01"
EXPECTED_RECORDS = 2343
MODEL_NAME = "openai/whisper-medium"


@dataclass(frozen=True)
class ASRConfig:
    """Immutable baseline settings; model weights are always loaded locally."""

    model_path: Path = WHISPER_MODEL_PATH
    model_name: str = MODEL_NAME
    language: str = "ar"
    task: str = "transcribe"
    temperature: float = 0.0
    do_sample: bool = False
    num_beams: int = 1
    max_new_tokens: int = 225
    sample_rate: int = 16000
