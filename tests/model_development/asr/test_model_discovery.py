import sys
from pathlib import Path
from types import ModuleType

import pytest

from airameet_ai.model_development.asr.config import MODEL_NAME
from airameet_ai.model_development.asr.model_loader import (
    REQUIRED_MODEL_FILES,
    discover_model_directory,
)


def _make_model(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_MODEL_FILES:
        (path / name).write_bytes(b"mock-model-file")
    return path


def _hub_mock(snapshot_download):
    module = ModuleType("huggingface_hub")
    module.snapshot_download = snapshot_download
    return module


def test_valid_configured_model_is_used_without_download(tmp_path, monkeypatch):
    local = _make_model(tmp_path / "local")
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        _hub_mock(lambda **_kwargs: pytest.fail("unexpected download")),
    )
    assert discover_model_directory(local, tmp_path / "cache") == local


def test_valid_cache_is_reused_and_offline_safe(tmp_path, monkeypatch):
    cached = _make_model(
        tmp_path
        / "cache"
        / "models--openai--whisper-medium"
        / "snapshots"
        / "revision123"
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        _hub_mock(lambda **_kwargs: pytest.fail("cache should prevent download")),
    )
    assert discover_model_directory(tmp_path / "missing", tmp_path / "cache") == cached


def test_missing_local_and_cache_downloads_official_snapshot(tmp_path, monkeypatch):
    cache = tmp_path / "persistent-cache"
    downloaded = _make_model(tmp_path / "downloaded-snapshot")
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(downloaded)

    monkeypatch.setitem(sys.modules, "huggingface_hub", _hub_mock(fake_download))
    result = discover_model_directory(tmp_path / "missing", cache)
    assert result == downloaded
    assert calls == [{"repo_id": MODEL_NAME, "cache_dir": str(cache.resolve())}]


def test_incomplete_local_and_cache_are_not_loaded(tmp_path, monkeypatch):
    local = tmp_path / "local"
    local.mkdir()
    (local / "config.json").write_text("{}")
    cache = tmp_path / "cache"
    incomplete = cache / "models--openai--whisper-medium/snapshots/old"
    incomplete.mkdir(parents=True)
    (incomplete / "config.json").write_text("{}")
    downloaded = _make_model(tmp_path / "complete-download")
    calls = []

    def fake_download(**_kwargs):
        calls.append(True)
        return str(downloaded)

    monkeypatch.setitem(sys.modules, "huggingface_hub", _hub_mock(fake_download))
    assert discover_model_directory(local, cache) == downloaded
    assert calls == [True]


def test_download_error_has_actionable_offline_message(tmp_path, monkeypatch):
    def fail_download(**_kwargs):
        raise OSError("offline")

    monkeypatch.setitem(sys.modules, "huggingface_hub", _hub_mock(fail_download))
    with pytest.raises(RuntimeError, match="Check internet access") as exc:
        discover_model_directory(tmp_path / "missing", tmp_path / "cache")
    assert "AIRAMEET_WHISPER_MODEL_PATH" in str(exc.value)
