from types import SimpleNamespace
import sys

import pytest

from app.api.config import Settings
from app.device import resolve_device


def install_runtime(monkeypatch, *, cuda=0, xpu=0, failures=()):
    attempted = []

    class Tensor:
        def __add__(self, other):
            return self

        def item(self):
            return 2

    def allocate(_, *, device):
        attempted.append(device)
        if device in failures:
            raise RuntimeError("kernel failed")
        return Tensor()

    def backend(count):
        return SimpleNamespace(is_available=lambda: count > 0, device_count=lambda: count)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=backend(cuda), xpu=backend(xpu), ones=allocate,
    ))
    return attempted


def test_auto_tries_another_gpu_when_first_kernel_fails(monkeypatch):
    attempted = install_runtime(monkeypatch, cuda=2, xpu=1, failures=("cuda:0",))
    assert resolve_device() == "cuda:1"
    assert attempted == ["cuda:0", "cuda:1"]


def test_auto_can_use_xpu_and_fall_back_to_cpu(monkeypatch):
    attempted = install_runtime(monkeypatch, cuda=1, xpu=1, failures=("cuda:0",))
    assert resolve_device() == "xpu:0"
    assert attempted == ["cuda:0", "xpu:0"]
    install_runtime(monkeypatch)
    assert resolve_device() == "cpu"


def test_explicit_cpu_does_not_probe_and_explicit_gpu_failure_is_reported(monkeypatch):
    attempted = install_runtime(monkeypatch, cuda=2, failures=("cuda:1",))
    monkeypatch.setenv("DEVICE", "cpu")
    assert Settings.from_env().device == "cpu"
    assert attempted == []
    with pytest.raises(RuntimeError, match="DEVICE=cuda:1 is unavailable"):
        resolve_device("cuda:1")
