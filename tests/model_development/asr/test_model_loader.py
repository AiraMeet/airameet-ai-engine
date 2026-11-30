import json
import sys
from types import SimpleNamespace

import pytest

from airameet_ai.model_development.asr.model_loader import (
    REQUIRED_MODEL_FILES,
    load_whisper,
    validate_model_directory,
)


def test_valid_local_model_directory(tmp_path):
    for name in REQUIRED_MODEL_FILES:
        (tmp_path / name).write_text("{}")
    assert validate_model_directory(tmp_path) == tmp_path


def test_missing_directory_and_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="directory"):
        validate_model_directory(tmp_path / "nope")
    (tmp_path / "config.json").write_text(json.dumps({}))
    with pytest.raises(FileNotFoundError, match="missing files"):
        validate_model_directory(tmp_path)


def test_loader_is_local_only_and_uses_cpu_dtype(tmp_path, monkeypatch):
    for name in REQUIRED_MODEL_FILES:
        (tmp_path / name).write_text("x")
    calls = []

    class FakeModel:
        def to(self, device):
            assert device == "cpu"

        def eval(self):
            pass

    class ProcessorLoader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append((path, kwargs))
            return object()

    class ModelLoader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append((path, kwargs))
            return FakeModel()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False), float16="f16", float32="f32"
    )
    fake_transformers = SimpleNamespace(
        AutoProcessor=ProcessorLoader, WhisperForConditionalGeneration=ModelLoader
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    _, _, device = load_whisper(tmp_path, "cpu")
    assert device == "cpu" and len(calls) == 2
    assert all(
        path == str(tmp_path) and kwargs["local_files_only"] is True
        for path, kwargs in calls
    )
    assert calls[1][1]["torch_dtype"] == "f32"


def test_loader_uses_cuda_float16_when_available(tmp_path, monkeypatch):
    for name in REQUIRED_MODEL_FILES:
        (tmp_path / name).write_text("x")
    calls = []

    class ProcessorLoader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append((path, kwargs))
            return object()

    class FakeModel:
        def to(self, device):
            assert device == "cuda"

        def eval(self):
            pass

    class ModelLoader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append((path, kwargs))
            return FakeModel()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            init=lambda: None,
            get_device_name=lambda _index: "Mock GPU",
            get_device_properties=lambda _index: SimpleNamespace(
                total_memory=8 * 1024**3
            ),
        ),
        float16="f16",
        float32="f32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoProcessor=ProcessorLoader,
            WhisperForConditionalGeneration=ModelLoader,
        ),
    )
    _, _, device = load_whisper(tmp_path, "cuda")
    assert device == "cuda" and calls[1][1]["torch_dtype"] == "f16"


def test_cuda_model_placement_failure_reloads_local_cpu_weights(tmp_path, monkeypatch):
    for name in REQUIRED_MODEL_FILES:
        (tmp_path / name).write_text("x")
    calls = []

    class ProcessorLoader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append(("processor", path, kwargs))
            return object()

    class FakeModel:
        def __init__(self, fail_cuda):
            self.fail_cuda = fail_cuda

        def to(self, device):
            if self.fail_cuda and device == "cuda":
                raise RuntimeError("CUDA context failed")

        def eval(self):
            pass

    class ModelLoader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append(("model", path, kwargs))
            return FakeModel(fail_cuda=kwargs["torch_dtype"] == "f16")

    cuda = SimpleNamespace(
        is_available=lambda: True,
        init=lambda: None,
        get_device_name=lambda _index: "Dynamic Test GPU",
        get_device_properties=lambda _index: SimpleNamespace(total_memory=4 * 1024**3),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=cuda, float16="f16", float32="f32"),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoProcessor=ProcessorLoader,
            WhisperForConditionalGeneration=ModelLoader,
        ),
    )
    _, model, device = load_whisper(tmp_path, "auto")
    assert device == "cpu" and model.fail_cuda is False
    assert [entry[2]["torch_dtype"] for entry in calls if entry[0] == "model"] == [
        "f16",
        "f32",
    ]
    assert all(entry[2]["local_files_only"] for entry in calls)
