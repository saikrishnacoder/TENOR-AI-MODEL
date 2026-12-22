"""Summarisation of history that no longer fits the context window.

The default summariser is deterministic and local: it condenses each folded
message to a labelled one-liner and caps the result. That keeps early context
(facts, names, constraints) available in a compressed form without needing a
model call, and it cannot recurse into the conversation.

A caller may pass any ``summariser(messages) -> str`` instead, for example one
backed by the local model, as long as it returns a short string.
"""

from __future__ import annotations

from collections.abc import Callable

from mie.context.schemas import Message

SUMMARY_PREFIX = "Summary of earlier conversation:"
DEFAULT_SUMMARY_CHARS = 800
MAX_SUMMARY_MESSAGES = 40

Summariser = Callable[[list[Message]], str]

_LABELS = {"user": "User", "assistant": "Assistant", "system": "Note"}


def extractive_summary(messages: list[Message], *, max_chars: int = DEFAULT_SUMMARY_CHARS) -> str:
    """Compress messages into labelled, truncated lines within ``max_chars``."""
    if not messages:
        return ""
    selected = messages[-MAX_SUMMARY_MESSAGES:]
    per_line = max(80, max_chars // len(selected) - 12)
    lines: list[str] = []
    for message in selected:
        text = " ".join(message.content.split())
        if len(text) > per_line:
            text = text[: max(0, per_line - 1)].rstrip() + "…"
        lines.append(f"- {_LABELS.get(message.role, message.role.title())}: {text}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[: max(0, max_chars - 1)].rstrip() + "…"
    return joined


def merge_summary(
    previous: str | None, folded: list[Message], summariser: Summariser | None = None
) -> str:
    """Fold ``folded`` into ``previous``, keeping the previous summary first."""
    add = (summariser or extractive_summary)(folded) if folded else ""
    add = add.strip()
    previous = (previous or "").strip()
    if not add:
        return previous
    if not previous:
        return add
    return f"{previous}\n{add}"


def format_summary(summary: str | None) -> str:
    summary = (summary or "").strip()
    return f"{SUMMARY_PREFIX}\n{summary}" if summary else ""
