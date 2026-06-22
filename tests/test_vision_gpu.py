import importlib.util
from pathlib import Path
import os
import torch

from pic_selecter import vision

def patch_env(monkeypatch, updates=None, deletes=None):
    env = os.environ.copy()
    if updates:
        env.update(updates)
    if deletes:
        for k in deletes:
            env.pop(k, None)
    monkeypatch.setattr(vision.os, "environ", env)

def _fake_device(kind: str):
    return type("FakeDevice", (), {"type": kind})()

def test_select_onnx_providers_prefers_cuda(monkeypatch):
    patch_env(monkeypatch, deletes=["PIC_SELECTER_RUNTIME"])
    monkeypatch.setattr(vision, "_device", lambda: _fake_device("cuda"))
    assert vision._select_onnx_providers(["CUDAExecutionProvider", "CPUExecutionProvider"]) == (
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        0,
    )

def test_select_onnx_providers_falls_back_to_cpu(monkeypatch):
    patch_env(monkeypatch, deletes=["PIC_SELECTER_RUNTIME"])
    monkeypatch.setattr(vision, "_device", lambda: _fake_device("cuda"))
    assert vision._select_onnx_providers(["CPUExecutionProvider"]) == (
        ["CPUExecutionProvider"],
        -1,
    )

def test_pyiqa_device_keeps_mps_on_cpu(monkeypatch):
    patch_env(monkeypatch, deletes=["PIC_SELECTER_PYIQA_DEVICE", "PIC_SELECTER_RUNTIME"])
    monkeypatch.setattr(vision, "_device", lambda: _fake_device("mps"))
    assert vision._pyiqa_device() == torch.device("cpu")

def test_runtime_cpu_forces_cpu_onnx(monkeypatch):
    patch_env(monkeypatch, updates={"PIC_SELECTER_RUNTIME": "cpu"})
    assert vision._select_onnx_providers(["CUDAExecutionProvider", "CPUExecutionProvider"]) == (
        ["CPUExecutionProvider"],
        -1,
    )

def test_runtime_gpu_requires_accelerator(monkeypatch):
    patch_env(monkeypatch, updates={"PIC_SELECTER_RUNTIME": "gpu"}, deletes=["PIC_SELECTER_DEVICE"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    vision._DEVICE = None
    try:
        try:
            vision._device()
        except vision.VisionUnavailable:
            pass
        else:
            raise AssertionError("expected VisionUnavailable")
    finally:
        vision._DEVICE = None

def test_reset_runtime_state_clears_cached_models():
    vision._DEVICE = "sentinel"
    vision._models["demo"] = object()
    vision.reset_runtime_state()
    assert vision._DEVICE is None
    assert vision._models == {}

def test_launcher_uses_single_gpu_expert_workflow():
    launcher_path = Path(__file__).resolve().parent.parent / "scripts" / "launcher.py"
    spec = importlib.util.spec_from_file_location("launcher_for_test", launcher_path)
    launcher = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(launcher)

    assert launcher.ask_modes(None) == ["expert"]
    assert launcher.ask_runtime(None) == "gpu"
    assert launcher.packages_for_modes(["expert"]) == ["-e", ".[expert,dev]"]

def test_launcher_cuda_backend_skips_installed_gpu_stack(monkeypatch):
    launcher_path = Path(__file__).resolve().parent.parent / "scripts" / "launcher.py"
    spec = importlib.util.spec_from_file_location("launcher_for_test_cuda", launcher_path)
    launcher = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(launcher)

    calls = []

    monkeypatch.setattr(launcher, "wants_cuda_backend", lambda modes, runtime="auto": True)
    monkeypatch.setattr(launcher, "_has_cuda_torch", lambda: True)
    monkeypatch.setattr(launcher, "_has_onnx_gpu", lambda: True)
    monkeypatch.setattr(launcher, "info", lambda text: None)

    def _record_install(packages, **kwargs):
        calls.append(("install", list(packages), kwargs))

    monkeypatch.setattr(launcher, "pip_install", _record_install)

    backend = launcher.ensure_runtime_backends(["expert"])

    assert backend.startswith("cuda:")
    assert calls == []
