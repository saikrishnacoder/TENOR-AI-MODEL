"""Deterministic backend used by the test suite.

It is a *scripted* backend: tests (and only tests) enqueue the exact replies a
model would give, so orchestration logic can be exercised without a GPU.
It is never selected by default and refuses to run in production.
"""
from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Sequence

from ..base import ChatMessage, Generation, InferenceError, ModelInfo, Usage, count_tokens_roughly


class ScriptedBackend:
    name = "scripted"

    def __init__(self, responses: Sequence[str] | None = None, default: str | None = None) -> None:
        self._queue: deque[str] = deque(responses or [])
        self._default = default
        self._fallback: Callable[[Sequence[ChatMessage]], str] | None = None
        self._lock = threading.Lock()
        self.calls: list[list[ChatMessage]] = []

    def enqueue(self, *responses: str) -> "ScriptedBackend":
        with self._lock:
            self._queue.extend(responses)
        return self

    def on_empty(self, fn: Callable[[Sequence[ChatMessage]], str]) -> "ScriptedBackend":
        self._fallback = fn
        return self

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        stop: Sequence[str] | None = None,
    ) -> Generation:
        with self._lock:
            self.calls.append(list(messages))
            if self._queue:
                text = self._queue.popleft()
            elif self._fallback is not None:
                text = self._fallback(messages)
            elif self._default is not None:
                text = self._default
            else:
                raise InferenceError("ScriptedBackend has no reply queued")
        prompt = sum(count_tokens_roughly(m.content) for m in messages)
        return Generation(
            text=text,
            usage=Usage(prompt_tokens=prompt, completion_tokens=count_tokens_roughly(text)),
            model="scripted",
            backend=self.name,
        )

    def info(self) -> ModelInfo:
        return ModelInfo(name="scripted", backend=self.name, context_window=4096)


class CountingEmbedder:
    """Small deterministic embedder for tests (same maths as the hashing one)."""

    name = "counting"
    dimensions = 64

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        from .embeddings import HashingEmbedder

        return HashingEmbedder(dimensions=self.dimensions).embed(texts)


__all__ = ["ScriptedBackend", "CountingEmbedder", "itertools"]
