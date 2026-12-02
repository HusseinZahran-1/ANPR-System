"""Select a single inference device supported by the installed PyTorch build."""

import logging
import re

logger = logging.getLogger(__name__)


def _probe(torch, device: str) -> None:
    # Allocation alone can succeed on a GPU that cannot run this wheel's kernels.
    (torch.ones(1, device=device) + 1).item()


def resolve_device(request: str = "auto") -> str:
    request = request.strip().lower()
    if request == "cpu":
        return "cpu"
    if request != "auto" and not re.fullmatch(r"(cuda|xpu)(:[0-9]+)?", request):
        raise ValueError("DEVICE must be auto, cpu, cuda[:index], or xpu[:index]")
    try:
        import torch
    except (ImportError, OSError) as exc:
        if request != "auto":
            raise RuntimeError(f"Cannot load PyTorch for DEVICE={request}") from exc
        return "cpu"

    if request != "auto":
        kind, _, index = request.partition(":")
        device = f"{kind}:{int(index or '0')}"
        try:
            _probe(torch, device)
        except (RuntimeError, AssertionError, OSError, ValueError) as exc:
            raise RuntimeError(f"DEVICE={device} is unavailable with this PyTorch build or driver") from exc
        return device

    # ROCm exposes its AMD devices through torch.cuda. XPU uses the Intel runtime.
    for kind in ("cuda", "xpu"):
        backend = getattr(torch, kind, None)
        try:
            count = backend.device_count() if backend is not None and backend.is_available() else 0
        except (RuntimeError, AssertionError, OSError, ValueError) as exc:
            logger.warning("Could not enumerate %s devices: %s", kind, exc)
            continue
        for index in range(count):
            device = f"{kind}:{index}"
            try:
                _probe(torch, device)
                return device
            except (RuntimeError, AssertionError, OSError, ValueError) as exc:
                logger.warning("Skipping unavailable device %s: %s", device, exc)
    return "cpu"


def device_label(device: str) -> str:
    if device == "cpu":
        return "CPU (no accelerator selected)"
    import torch

    kind, _, index = device.partition(":")
    backend = getattr(torch, kind)
    name = backend.get_device_name(int(index or "0"))
    return f"{name} ({device})"
