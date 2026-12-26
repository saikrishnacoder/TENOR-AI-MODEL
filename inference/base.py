"""Shared types for every inference backend."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


class InferenceError(RuntimeError):
    """Raised when a backend cannot serve a request (not a model refusal)."""


class InferenceRateLimited(InferenceError):
    def __init__(self, retry_after: int = 60):
        super().__init__("Inference request limit reached")
        self.retry_after = retry_after


@dataclass(frozen=True)
class ChatMessage:
    role: str  # system | user | assistant | tool
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True)
class Generation:
    text: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    backend: str = ""
    stop_reason: str = "stop"

    @property
    def tokens_per_second(self) -> float | None:
        return None


@dataclass(frozen=True)
class ChatResult(Generation):
    """Alias kept for readability where a completion is a chat turn."""


@dataclass(frozen=True)
class ModelInfo:
    name: str
    backend: str
    parameter_count: int | None = None
    context_window: int | None = None
    license: str = "unknown"
    device: str = "cpu"


class Backend(Protocol):
    """Contract every inference backend implements."""

    name: str

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        stop: Sequence[str] | None = None,
    ) -> Generation: ...

    def info(self) -> ModelInfo: ...


class Embedder(Protocol):
    name: str
    dimensions: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def count_tokens_roughly(text: str) -> int:
    """Cheap token estimate used when a backend does not report usage."""
    return max(1, len(text) // 4)


def coerce_messages(messages: Sequence[ChatMessage | dict[str, Any]]) -> list[ChatMessage]:
    out: list[ChatMessage] = []
    for message in messages:
        if isinstance(message, ChatMessage):
            out.append(message)
        else:
            out.append(ChatMessage(role=str(message.get("role", "user")), content=str(message.get("content", ""))))
    return out
