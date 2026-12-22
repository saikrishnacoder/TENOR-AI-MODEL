"""Hardware detection entry point with a small TTL cache.

Values come from the operating system and the NVIDIA driver only; probes that
cannot run report why. No value is estimated.
"""

from __future__ import annotations

import importlib.util
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from mie.hardware.gpu import probe_gpu
from mie.hardware.system import (
    probe_cpu,
    probe_disk,
    probe_git,
    probe_memory,
    probe_os,
    probe_python,
)
from mie.models.schemas import HardwareResponse, TorchInfo

if TYPE_CHECKING:
    from mie.config.settings import Settings

_cache: tuple[float, HardwareResponse] | None = None


def clear_cache() -> None:
    """Drop the cached hardware report (next call re-probes)."""
    global _cache
    _cache = None


def probe_torch() -> TorchInfo:
    """Report the installed PyTorch and its CUDA runtime, or honest absence."""
    if importlib.util.find_spec("torch") is None:
        return TorchInfo(installed=False)
    try:
        import torch  # noqa: PLC0415 — optional heavy import, only when installed
    except Exception:
        return TorchInfo(installed=False)

    version_module = getattr(torch, "version", None)
    return TorchInfo(
        installed=True,
        version=getattr(torch, "__version__", None),
        cuda_available=bool(torch.cuda.is_available()),
        cuda_version=getattr(version_module, "cuda", None),
    )


def detect_hardware(settings: Settings | None = None, *, refresh: bool = False) -> HardwareResponse:
    """Return cached hardware facts, re-probing when the cache is stale."""
    global _cache
    if settings is None:
        from mie.config.settings import get_settings  # noqa: PLC0415 — avoids import cycle

        settings = get_settings()

    now = time.monotonic()
    if not refresh and _cache is not None:
        cached_at, cached = _cache
        if now - cached_at < settings.hardware_cache_seconds:
            return cached

    timeout = settings.nvidia_smi_timeout_seconds
    payload = HardwareResponse(
        captured_at=datetime.now(UTC),
        os=probe_os(),
        python=probe_python(),
        git=probe_git(timeout),
        cpu=probe_cpu(),
        memory=probe_memory(),
        disk=probe_disk(settings.data_dir),
        gpu=probe_gpu(timeout),
        torch=probe_torch(),
    )
    _cache = (now, payload)
    return payload


__all__ = ["clear_cache", "detect_hardware", "probe_torch"]
