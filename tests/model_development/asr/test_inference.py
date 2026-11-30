import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

from airameet_ai.model_development.asr.inference import transcribe


def test_generation_parameters(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext)
    )

    class Values:
        def to(self, device):
            return self

    class Processor:
        def __call__(self, *_args, **kwargs):
            assert kwargs["sampling_rate"] == 16000
            return {"input_features": Values()}

        def batch_decode(self, *_args, **_kwargs):
            return ["output"]

    class Model:
        def generate(self, **kwargs):
            assert kwargs["temperature"] == 0
            assert kwargs["language"] == "ar"
            assert kwargs["task"] == "transcribe"
            assert kwargs["do_sample"] is False
            assert kwargs["num_beams"] == 1
            assert kwargs["max_new_tokens"] == 225
            return [1]

    assert (
        transcribe(np.zeros(10, dtype=np.float32), Processor(), Model(), "cpu")
        == "output"
    )
