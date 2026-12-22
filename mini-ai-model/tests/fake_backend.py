"""Mock backend used by the engine and API tests: no real runtime involved."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

from mie.inference.types import (
    GenerationOptions,
    GenerationResult,
    StreamChunk,
    TokenStats,
)
from mie.models.schemas import ModelConfig


class FakeBackend:
    """Scripted backend: records calls and replays canned generations."""

    name = "fake"
    weights_in_memory = True

    def __init__(self, *, available: bool = True, reason: str | None = None) -> None:
        self.available = available
        self.reason = reason
        self.calls: list[tuple[str, str, GenerationOptions]] = []
        self.loaded: str | None = None
        self.device: str | None = None
        self.fail_load: Exception | None = None
        self.fail_generate: Exception | None = None
        self.text = "hello from the mock model"
        self._cancel_after = 0
        self.lock = threading.Lock()

    def availability(self) -> tuple[bool, str | None]:
        return self.available, self.reason

    def supports_gpu_offload(self) -> bool:
        return True

    def load(
        self, model_id: str, model_path: Path, config: ModelConfig, *, device: str = "cpu"
    ) -> str:
        if self.fail_load is not None:
            raise self.fail_load
        with self.lock:
            self.loaded = model_id
            self.device = device
        return f"fake:{device}"

    def unload(self) -> None:
        with self.lock:
            self.loaded = None
            self.device = None

    def is_loaded(self) -> bool:
        return self.loaded is not None

    def loaded_model(self) -> str | None:
        return self.loaded

    def generate(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        cancel: threading.Event | None = None,
    ) -> GenerationResult:
        if self.fail_generate is not None:
            raise self.fail_generate
        self.calls.append(("generate", prompt, options))
        started = time.perf_counter()
        stats = TokenStats(
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(self.text.split()),
            total_tokens=len(prompt.split()) + len(self.text.split()),
            duration_ms=round((time.perf_counter() - started) * 1000 + 12.3, 1),
            time_to_first_token_ms=5.0,
            tokens_per_second=42.0,
            usage_source="mock",
        )
        return GenerationResult(
            model_id=self.loaded or "",
            text=self.text,
            finish_reason="stop",
            stats=stats,
            device=self.device or "cpu",  # type: ignore[arg-type]
        )

    def stream(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        if self.fail_generate is not None:
            raise self.fail_generate
        self.calls.append(("stream", prompt, options))
        pieces = self.text.split(" ")
        index = 0
        for piece in pieces:
            if cancel is not None and cancel.is_set():
                yield StreamChunk(index=index, done=True, finish_reason="cancelled")
                return
            yield StreamChunk(delta=piece + " ", index=index)
            index += 1
        stats = TokenStats(
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(pieces),
            total_tokens=len(prompt.split()) + len(pieces),
            duration_ms=15.0,
            tokens_per_second=30.0,
            usage_source="mock",
        )
        yield StreamChunk(index=index, done=True, finish_reason="stop", stats=stats)
