from types import SimpleNamespace

from airameet_ai.model_development.asr.hardware import detect_hardware
from airameet_ai.model_development.asr.profiling import device_info


def _torch(*, available=True, init=None, name="Test GPU"):
    cuda = SimpleNamespace(
        is_available=lambda: available,
        init=init or (lambda: None),
        get_device_name=lambda _index: name,
        get_device_properties=lambda _index: SimpleNamespace(total_memory=12 * 1024**3),
    )
    return SimpleNamespace(cuda=cuda, float16="fp16", float32="fp32")


def test_cpu_selection_avoids_cuda_initialization():
    calls = []
    torch = _torch(available=True, init=lambda: calls.append("init"))
    config = detect_hardware("cpu", torch)
    assert config.device == "cpu"
    assert config.precision == "float32" and config.torch_dtype == "fp32"
    assert config.cuda_available is False
    assert calls == []


def test_unavailable_cuda_selects_cpu():
    config = detect_hardware(torch_module=_torch(available=False))
    assert config.device == "cpu" and config.precision == "float32"


def test_cuda_selection_reads_name_and_memory_dynamically():
    config = detect_hardware(torch_module=_torch(name="Detected Device"))
    assert config.device == "cuda" and config.cuda_available
    assert config.device_name == "Detected Device"
    assert config.precision == "float16" and config.torch_dtype == "fp16"
    assert config.total_gpu_memory_gb == 12


def test_cuda_check_or_initialization_errors_fall_back_to_cpu():
    detection_failure = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: (_ for _ in ()).throw(RuntimeError("probe failed"))
        ),
        float32="fp32",
    )
    assert detect_hardware(torch_module=detection_failure).device == "cpu"

    init_failure = _torch(
        init=lambda: (_ for _ in ()).throw(RuntimeError("context failed"))
    )
    result = detect_hardware(torch_module=init_failure)
    assert result.device == "cpu" and result.fallback_reason == "context failed"


def test_cpu_profile_uses_null_gpu_memory():
    result = device_info("cpu")
    assert result == {
        "device": "cpu",
        "device_name": "CPU",
        "precision": "float32",
        "cuda_available": False,
        "peak_allocated_vram_gb": None,
        "peak_reserved_vram_gb": None,
    }


def test_cuda_profile_collects_peak_memory(monkeypatch):
    import sys

    torch = _torch()
    torch.cuda.max_memory_allocated = lambda: 2 * 1024**3
    torch.cuda.max_memory_reserved = lambda: 3 * 1024**3
    monkeypatch.setitem(sys.modules, "torch", torch)
    result = device_info("cuda")
    assert result["device_name"] == "Test GPU"
    assert result["peak_allocated_vram_gb"] == 2
    assert result["peak_reserved_vram_gb"] == 3
