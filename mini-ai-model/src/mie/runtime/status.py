"""Runtime status reporting: actual backend, loaded model and readiness."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mie.hardware.detector import detect_hardware
from mie.inference.llamacpp import build_backend
from mie.models.lifecycle import ModelState
from mie.runtime.config import RuntimeConfig

if TYPE_CHECKING:
    from mie.config.settings import Settings
    from mie.inference.engine import InferenceEngine
    from mie.models.manager import ModelManager

_ACTIVE_STATES = ("loading", "unloading", "error")
_STATE_PRIORITY = {"loading": 0, "unloading": 1, "error": 2}


def _backend_details(
    engine: InferenceEngine | None,
) -> tuple[str, bool, str | None, bool, str | None, str | None]:
    """Return (name, available, reason, supports_gpu_offload, loaded, device)."""
    if engine is not None:
        try:
            status = engine.status()
        except Exception as exc:
            name = getattr(getattr(engine, "backend", None), "name", "unknown")
            return name, False, f"backend status failed: {exc}", False, None, None
        return (
            status.backend,
            status.backend_available,
            status.backend_reason,
            status.supports_gpu_offload,
            status.loaded_model,
            status.device,
        )
    try:
        backend, _reason = build_backend()
        available, detail = backend.availability()
        supports_gpu = backend.supports_gpu_offload()
    except Exception as exc:
        return "unknown", False, f"backend initialization failed: {exc}", False, None, None
    if not available:
        return backend.name, False, detail, supports_gpu, None, None
    return backend.name, True, detail, supports_gpu, None, None


def _lifecycle_activity(
    manager: ModelManager | None, loaded_model: str | None
) -> tuple[str | None, str | None]:
    """Current lifecycle state and last error, only when no model is loaded."""
    if loaded_model is not None:
        return ModelState.READY.value, None
    if manager is None:
        return None, None
    try:
        rows = manager.registry.states_in(_ACTIVE_STATES)
    except Exception:
        return None, None
    if not rows:
        return None, None
    row = min(
        rows,
        key=lambda item: (_STATE_PRIORITY.get(item["state"], 99), item["model_id"]),
    )
    state = str(row["state"])
    error = row["detail"] if state == ModelState.ERROR.value else None
    return state, error


def runtime_status(
    settings: Settings,
    config: RuntimeConfig | None = None,
    *,
    loaded_model: str | None = None,
    engine: InferenceEngine | None = None,
    manager: ModelManager | None = None,
) -> dict[str, object]:
    """Describe the real runtime: backend availability, load state and readiness."""
    config = config or RuntimeConfig()
    hardware = detect_hardware(settings)
    device, reason = config.resolve_device(hardware.gpu)
    primary = hardware.gpu.devices[0] if hardware.gpu.devices else None

    (
        backend_name,
        available,
        backend_reason,
        supports_gpu_offload,
        engine_loaded,
        engine_device,
    ) = _backend_details(engine)

    if engine is not None:
        loaded = engine_loaded
    elif manager is not None and manager.loaded_model is not None:
        loaded = manager.loaded_model.model_id
    else:
        loaded = loaded_model

    if loaded is not None and engine_device in ("cpu", "cuda"):
        device = engine_device
        reason = f"Model loaded on {engine_device}"

    inference_ready = False
    if loaded is not None and engine is not None:
        try:
            inference_ready = engine.is_model_ready(loaded)
        except Exception:
            inference_ready = False

    gpu_offload: bool | None = None
    if loaded is not None and engine is not None and device in ("cpu", "cuda"):
        gpu_offload = device == "cuda"

    model_state, runtime_error = _lifecycle_activity(manager, loaded)

    return {
        "device": device,
        "device_reason": reason,
        "backend": backend_name,
        "backend_available": available,
        "backend_reason": backend_reason,
        "loaded_model": loaded,
        "model_dir": str(settings.model_directory),
        "threads": config.effective_threads(hardware.cpu.logical_cores),
        "context_length": config.n_ctx,
        "gpu_available": hardware.gpu.available,
        "vram_total_mb": primary.vram_total_mb if primary else None,
        "inference_ready": inference_ready,
        "model_state": model_state,
        "runtime_error": runtime_error,
        "supports_gpu_offload": supports_gpu_offload,
        "gpu_offload": gpu_offload,
        "cpu_available": hardware.cpu.logical_cores >= 1,
        "cuda_available": hardware.gpu.available and bool(hardware.gpu.devices),
    }
