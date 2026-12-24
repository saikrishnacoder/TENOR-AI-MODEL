"""Inference engine: one loaded model, memory-aware, with recorded statistics.

The engine sits between the HTTP layer and the runtime backend. It decides
*whether* a load fits this machine (RAM, VRAM, the optional storage/memory
budget), refuses instead of guessing, keeps exactly one model resident unless
the backend says otherwise, and remembers the statistics of recent
generations. It never fabricates output: every error is a typed failure.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from mie.config.settings import Settings
from mie.core.exceptions import (
    BackendOutOfMemoryError,
    BackendUnavailableError,
    InferenceError,
    InsufficientMemoryError,
    ModelBusyError,
    ModelNotLoadedError,
)
from mie.hardware.detector import detect_hardware
from mie.inference.base import InferenceBackend
from mie.inference.types import (
    GenerationOptions,
    GenerationResult,
    InferenceStatus,
    StreamChunk,
    TokenStats,
)
from mie.models.lifecycle import ModelState
from mie.models.manager import ModelLoader, ModelManager
from mie.models.schemas import ModelConfig

logger = logging.getLogger("mie.inference.engine")

BYTES_PER_GIB = 1024**3
CONTEXT_SCRATCH_FACTOR = 1.15  # KV cache + graph overhead over raw weights
STATS_HISTORY = 10


def _memory_hints(detail: str) -> bool:
    lowered = detail.lower()
    return any(
        hint in lowered
        for hint in ("out of memory", "not enough memory", "failed to allocate", "bad_alloc")
    )


@dataclass(frozen=True)
class MemoryBudget:
    total_ram_gb: float | None
    available_ram_gb: float | None
    total_vram_mb: int | None
    quota_gb: float | None


class InferenceEngine(ModelLoader):
    """Loads one model through the backend and generates text with it."""

    weights_in_memory = True

    def __init__(
        self,
        settings: Settings,
        manager: ModelManager,
        backend: InferenceBackend,
        *,
        hardware_provider=None,
    ) -> None:
        self.settings = settings
        self.manager = manager
        self.backend = backend
        self._hardware_provider = hardware_provider or (lambda: detect_hardware(settings))
        self._stats_history: deque[TokenStats] = deque(maxlen=STATS_HISTORY)
        # A semaphore can be released by a different worker thread. Starlette
        # may resume a synchronous streaming iterator on different pool
        # threads between tokens, so a thread-owned lock cannot span yields.
        self._runtime_gate = threading.Semaphore(1)

    # ---- memory ----------------------------------------------------------
    def memory_budget(self) -> MemoryBudget:
        try:
            hardware = self._hardware_provider()
            total_ram = float(hardware.memory.total_gb)
            available_ram = float(hardware.memory.available_gb)
            devices = hardware.gpu.devices if hardware.gpu.available else []
            total_vram = max((int(d.vram_total_mb) for d in devices), default=None)
        except Exception:
            logger.warning("Hardware probe failed; memory budget unknown", exc_info=True)
            return MemoryBudget(None, None, None, self.settings.storage_quota_gb)
        return MemoryBudget(
            total_ram_gb=total_ram,
            available_ram_gb=available_ram,
            total_vram_mb=total_vram,
            quota_gb=self.settings.storage_quota_gb,
        )

    def estimated_memory_gb(self, entry, config: ModelConfig) -> float:
        """Weights plus KV-cache scratch for the requested context."""
        weights_gb = entry.size_bytes / BYTES_PER_GIB
        scratch = weights_gb * CONTEXT_SCRATCH_FACTOR - weights_gb
        context_share = min(1.0, config.context_length / max(entry.context_length, 1))
        return weights_gb + scratch * context_share

    def _check_memory(self, entry, config: ModelConfig, device: str) -> MemoryBudget:
        budget = self.memory_budget()
        needed_gb = self.estimated_memory_gb(entry, config)
        if budget.total_ram_gb is not None and needed_gb > budget.total_ram_gb:
            raise InsufficientMemoryError(
                f"{entry.model_id} needs about {needed_gb:.1f} GB with this context but the "
                f"machine reports {budget.total_ram_gb:.1f} GB of RAM",
                model_id=entry.model_id,
                needed_gb=round(needed_gb, 2),
                available_gb=budget.total_ram_gb,
            )
        if device == "cuda" and entry.min_vram_mb:
            if budget.total_vram_mb is None:
                raise InsufficientMemoryError(
                    "GPU execution requested but no CUDA device is present",
                    model_id=entry.model_id,
                )
            if entry.min_vram_mb > budget.total_vram_mb:
                raise InsufficientMemoryError(
                    f"{entry.model_id} asks for {entry.min_vram_mb} MB of VRAM but the GPU "
                    f"reports {budget.total_vram_mb} MB",
                    model_id=entry.model_id,
                    needed_mb=entry.min_vram_mb,
                    available_mb=budget.total_vram_mb,
                )
        return budget

    def choose_device(self, entry, requested: str = "auto") -> str:
        """Pick cuda when explicitly asked or when the machine can offload, else cpu."""
        if requested == "cpu":
            return "cpu"
        gpu_supported = self.backend.supports_gpu_offload()
        if requested == "cuda":
            if not gpu_supported:
                raise BackendUnavailableError(
                    f"{self.backend.name} was not built with GPU offload support",
                    backend=self.backend.name,
                    requested_device="cuda",
                )
            return "cuda"
        if not gpu_supported:
            return "cpu"
        budget = self.memory_budget()
        if not budget.total_vram_mb:
            return "cpu"
        if entry.min_vram_mb > 0:
            return "cuda" if budget.total_vram_mb >= entry.min_vram_mb else "cpu"
        weights_mb = entry.size_bytes / (1024**2)
        if weights_mb * CONTEXT_SCRATCH_FACTOR <= budget.total_vram_mb:
            return "cuda"
        return "cpu"

    # ---- loading ---------------------------------------------------------
    def load(self, model_id: str, path: Path, config: ModelConfig) -> str:
        """ModelLoader protocol entry point called by ``ModelManager.load``."""
        entry = self.manager.catalog.by_id(model_id)
        if entry is None:
            raise ModelNotLoadedError(f"unknown model {model_id!r}")
        device = self.choose_device(entry, config.device)
        self._check_memory(entry, config, device)

        with self._runtime_gate:
            if self.backend.is_loaded() and self.backend.loaded_model() != model_id:
                raise ModelBusyError(
                    f"unload {self.backend.loaded_model()!r} first",
                    model_id=model_id,
                    loaded=self.backend.loaded_model(),
                )
            try:
                loader_name = self.backend.load(model_id, path, config, device=device)
            except Exception as exc:
                detail = str(exc) or exc.__class__.__name__
                if _memory_hints(detail) or isinstance(exc, BackendOutOfMemoryError):
                    raise BackendOutOfMemoryError(
                        f"the runtime ran out of memory loading {model_id}",
                        model_id=model_id,
                        detail=detail,
                    ) from exc
                raise
        logger.info("Inference runtime loaded %s via %s", model_id, loader_name)
        return loader_name

    def unload(self, model_id: str) -> None:
        with self._runtime_gate:
            self.backend.unload()
        logger.info("Inference runtime released %s", model_id)

    # ---- generation ------------------------------------------------------
    def _ready_model(self) -> str:
        loaded = self.manager.loaded_model
        if loaded is None or not self.backend.is_loaded():
            raise ModelNotLoadedError("load a model first (POST /api/v1/models/{id}/load)")
        return loaded.model_id

    def _options(self, options: GenerationOptions) -> GenerationOptions:
        return options

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        model_id: str | None = None,
        cancel: threading.Event | None = None,
    ) -> GenerationResult:
        # llama.cpp owns mutable native state and is not safe to call while a
        # second request or load/unload operation uses the same model object.
        with self._runtime_gate:
            current = self._ready_model()
            if model_id and model_id != current:
                raise ModelBusyError(
                    f"{model_id!r} is not the loaded model",
                    model_id=model_id,
                    loaded=current,
                )
            try:
                result = self.backend.generate(
                    prompt, self._options(options), system_prompt=system_prompt, cancel=cancel
                )
            except BackendOutOfMemoryError:
                raise
            except Exception as exc:
                raise self._runtime_failure(exc, current) from exc
        self._record(result.stats)
        return result

    def stream(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        model_id: str | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        # Hold the runtime gate for the full iterator lifetime so the native
        # context cannot be unloaded or used concurrently. A semaphore is
        # intentional here because the web worker may change between yields.
        with self._runtime_gate:
            current = self._ready_model()
            if model_id and model_id != current:
                raise ModelBusyError(
                    f"{model_id!r} is not the loaded model",
                    model_id=model_id,
                    loaded=current,
                )
            for chunk in self._stream_safe(prompt, options, current, system_prompt, cancel):
                if chunk.done and chunk.stats is not None:
                    self._record(chunk.stats)
                yield chunk

    def _stream_safe(self, prompt, options, current, system_prompt, cancel):
        try:
            yield from self.backend.stream(
                prompt, self._options(options), system_prompt=system_prompt, cancel=cancel
            )
        except BackendOutOfMemoryError:
            raise
        except Exception as exc:
            raise self._runtime_failure(exc, current) from exc

    def _runtime_failure(self, exc: Exception, model_id: str) -> Exception:
        """Translate an untyped backend failure into a typed one."""
        detail = str(exc) or exc.__class__.__name__
        if _memory_hints(detail) or isinstance(exc, BackendOutOfMemoryError):
            return BackendOutOfMemoryError(
                f"the runtime ran out of memory during generation for {model_id}",
                model_id=model_id,
                detail=detail,
            )
        return InferenceError(
            f"generation failed in {self.backend.name}: {detail}",
            model_id=model_id,
            detail=detail,
        )

    def _record(self, stats: TokenStats) -> None:
        self._stats_history.append(stats)

    # ---- status ----------------------------------------------------------
    def status(self) -> InferenceStatus:
        available, reason = self.backend.availability()
        loaded = self.manager.loaded_model
        return InferenceStatus(
            backend=self.backend.name,
            backend_available=available,
            backend_reason=reason,
            supports_gpu_offload=self.backend.supports_gpu_offload(),
            loaded_model=loaded.model_id if loaded else None,
            device="cuda"
            if loaded and loaded.loader.endswith(":cuda")
            else "cpu"
            if loaded
            else None,
            model_dir=str(self.manager.model_dir),
            last_generation=self._stats_history[-1] if self._stats_history else None,
            recent_generations=len(self._stats_history),
        )

    def is_model_ready(self, model_id: str) -> bool:
        loaded = self.manager.loaded_model
        return (
            loaded is not None
            and loaded.model_id == model_id
            and self.manager.state(model_id) is ModelState.READY
            and self.backend.is_loaded()
        )
