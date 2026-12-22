"""Runtime status reporting: what would run, and what is loaded."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mie.hardware.detector import detect_hardware
from mie.inference.base import UnimplementedBackend
from mie.runtime.config import RuntimeConfig

if TYPE_CHECKING:
    from mie.config.settings import Settings


def runtime_status(
    settings: Settings,
    config: RuntimeConfig | None = None,
    *,
    loaded_model: str | None = None,
) -> dict[str, object]:
    """Describe the runtime truthfully: nothing is loaded in Phase 2."""
    config = config or RuntimeConfig()
    hardware = detect_hardware(settings)
    device, reason = config.resolve_device(hardware.gpu)
    backend = UnimplementedBackend()
    available, backend_reason = backend.availability()
    primary = hardware.gpu.devices[0] if hardware.gpu.devices else None

    return {
        "device": device,
        "device_reason": reason,
        "backend": backend.name,
        "backend_available": available,
        "backend_reason": backend_reason,
        "loaded_model": loaded_model,
        "model_dir": str(settings.model_directory),
        "threads": config.effective_threads(hardware.cpu.logical_cores),
        "context_length": config.n_ctx,
        "gpu_available": hardware.gpu.available,
        "vram_total_mb": primary.vram_total_mb if primary else None,
    }
