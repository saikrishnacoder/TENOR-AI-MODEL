"""Token counting for context budgets.

Counting is pluggable: a real tokenizer is used when the inference backend
exposes one (llama.cpp does), and a documented heuristic otherwise. Budgets are
conservative only if the counter over-estimates slightly, so the heuristic
rounds up on both characters and words.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from mie.context.schemas import Message


@runtime_checkable
class TokenCounter(Protocol):
    """Counts tokens in a string."""

    name: str

    def count(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """Estimate without a tokenizer: ~4 characters or ~1.3 tokens per word."""

    name = "heuristic"
    estimated = True

    def count(self, text: str) -> int:
        if not text.strip():
            return 0
        by_chars = math.ceil(len(text) / 4)
        by_words = math.ceil(len(text.split()) * 1.3)
        return max(1, by_chars, by_words)


class CallableTokenCounter:
    """Adapt any ``text -> int`` callable, with a fallback if it raises."""

    def __init__(
        self,
        counter: Callable[[str], int],
        *,
        name: str = "callable",
        fallback: TokenCounter | None = None,
    ) -> None:
        self._counter = counter
        self.name = name
        self.estimated = False
        self._fallback = fallback if fallback is not None else HeuristicTokenCounter()

    def count(self, text: str) -> int:
        try:
            return max(0, int(self._counter(text)))
        except Exception:  # noqa: BLE001 - a broken tokenizer must not break a chat
            return self._fallback.count(text)


def backend_token_counter(backend: object, *, name: str = "backend") -> TokenCounter:
    """Use ``backend.count_tokens(text)`` when present, else the heuristic."""
    counter = getattr(backend, "count_tokens", None)
    if callable(counter):
        return CallableTokenCounter(counter, name=name)
    return HeuristicTokenCounter()


def count_messages(counter: TokenCounter, messages: list[Message]) -> int:
    return sum(counter.count(message.content) for message in messages)


def apply_token_counts(counter: TokenCounter, messages: list[Message]) -> list[Message]:
    """Return copies of ``messages`` with their ``tokens`` field filled in."""
    return [
        message.model_copy(update={"tokens": counter.count(message.content)})
        for message in messages
    ]
