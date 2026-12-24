"""Pluggable inference backend contract.

A backend owns the real runtime (llama.cpp today). It must never invent text:
if the runtime is missing, the model cannot load, or generation fails, it
raises a typed error instead of returning a canned reply.

Backends are synchronous; the HTTP layer moves streaming work to a thread. The
``cancel`` event is checked between tokens where the runtime allows it.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from mie.core.exceptions import BackendUnavailableError
from mie.inference.types import GenerationOptions, GenerationResult, StreamChunk
from mie.models.schemas import ModelConfig


class InferenceBackend(Protocol):
    name: str
    weights_in_memory: bool

    def availability(self) -> tuple[bool, str | None]:
        """Return (usable, reason-or-None) for this machine."""

    def supports_gpu_offload(self) -> bool: ...

    def load(self, model_id: str, model_path: Path, config: ModelConfig, *, device: str) -> str:
        """Load weights and return the loader name; raise a typed error on failure."""

    def unload(self) -> None: ...

    def is_loaded(self) -> bool: ...

    def loaded_model(self) -> str | None: ...

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        cancel: threading.Event | None = None,
    ) -> GenerationResult: ...

    def stream(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[StreamChunk]: ...


class UnimplementedBackend:
    """Kept for compatibility: a backend that always refuses to generate."""

    name = "none"
    weights_in_memory = False

    def availability(self) -> tuple[bool, str | None]:
        return False, "No inference backend is implemented yet"

    def supports_gpu_offload(self) -> bool:
        return False

    def load(
        self, model_id: str, model_path: Path, config: ModelConfig, *, device: str = "cpu"
    ) -> str:
        raise BackendUnavailableError("No inference backend is implemented yet")

    def unload(self) -> None:
        return None

    def is_loaded(self) -> bool:
        return False

    def loaded_model(self) -> str | None:
        return None

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        cancel: threading.Event | None = None,
    ) -> GenerationResult:
        raise BackendUnavailableError("No inference backend is implemented yet")

    def stream(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        raise BackendUnavailableError("No inference backend is implemented yet")


def unusable_backends(backends: list[InferenceBackend]) -> list[tuple[str, str]]:
    """(name, reason) for every backend this machine cannot use."""
    unusable: list[tuple[str, str]] = []
    for backend in backends:
        available, reason = backend.availability()
        if not available:
            unusable.append((backend.name, reason or "unavailable"))
    return unusable
