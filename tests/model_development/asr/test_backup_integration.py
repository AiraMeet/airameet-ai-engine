import json
from pathlib import Path

import pytest

from airameet_ai.model_development.asr.checkpoint_manager import restore_backup

BACKUP = Path("/home/abdelrahmanelhelbawy/Downloads/AI_ASR_01_Baseline_Backup")


@pytest.mark.integration
def test_restore_full_historical_baseline_without_inference(tmp_path):
    if not BACKUP.is_dir():
        pytest.skip("Local historical backup is not available")
    source_score = (BACKUP / "baseline_scorecard.json").read_bytes()
    result = restore_backup(BACKUP, tmp_path / "restored")
    assert result["total"] == 2343
    assert result["successful"] == 2343 and result["failed"] == 0
    assert (tmp_path / "restored/baseline_scorecard.json").read_bytes() == source_score
    score = json.loads(source_score)
    assert score["metrics"]["overall"]["WER"] == pytest.approx(0.8751385669656354)
