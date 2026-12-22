"""Assemble one prompt from system instructions, memory, history and the prompt.

``ContextBuilder`` is pure: it reads nothing and writes nothing, so it can be
tested and reused independently of storage. It reports exactly what it kept,
what it dropped, how it folded dropped turns into a summary, and how many tokens
each part used, so callers can persist the summary and surface the numbers.
"""

from __future__ import annotations

from mie.config.settings import ContextStrategy
from mie.context.budget import TokenBudgetManager
from mie.context.schemas import (
    STRATEGIES,
    ContextWindow,
    Message,
    TokenUsage,
)
from mie.context.summarise import Summariser, format_summary, merge_summary
from mie.context.tokens import HeuristicTokenCounter, TokenCounter
from mie.core.exceptions import ContextOverflowError

MESSAGE_OVERHEAD_TOKENS = 5
MAX_SUMMARY_ROUNDS = 4

_ROLE_TITLES = {"system": "System", "user": "User", "assistant": "Assistant"}


def render_prompt(
    *,
    system_instructions: str | None,
    summary: str | None,
    messages: list[Message],
    prompt: str | None,
) -> str:
    """Render the exact text handed to the model, ending with its turn marker."""
    parts: list[str] = []
    if system_instructions:
        parts.append(f"### System:\n{system_instructions}")
    summary_block = format_summary(summary)
    if summary_block:
        parts.append(summary_block)
    for message in messages:
        parts.append(f"### {_ROLE_TITLES.get(message.role, message.role)}:\n{message.content}")
    if prompt:
        parts.append(f"### User:\n{prompt}")
    parts.append("### Assistant:")
    return "\n\n".join(parts)


class ContextBuilder:
    """Builds a token-budgeted context window without touching storage."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        budget: TokenBudgetManager | None = None,
        summariser: Summariser | None = None,
        default_strategy: ContextStrategy = "summarise",
    ) -> None:
        self.counter = token_counter or HeuristicTokenCounter()
        self.budget = budget or TokenBudgetManager()
        self.summariser = summariser
        self.default_strategy = default_strategy

    def _cost(self, message: Message) -> int:
        tokens = message.tokens or self.counter.count(message.content)
        return tokens + MESSAGE_OVERHEAD_TOKENS

    def _fit_summary(self, summary: str | None, allowed_tokens: int) -> str | None:
        """Shrink the summary until it fits the room left after system and prompt."""
        if not summary:
            return None
        text = summary.strip()
        while text and self.counter.count(format_summary(text)) > allowed_tokens:
            excess = self.counter.count(format_summary(text)) - allowed_tokens
            cut = max(1, min(len(text), excess * 3))
            text = text[:-cut].rstrip()
        return text or None

    def build(
        self,
        *,
        history: list[Message],
        prompt: str | None = None,
        system_instructions: str | None = None,
        summary: str | None = None,
        session_id: str = "",
        max_context_tokens: int | None = None,
        reserved_output_tokens: int | None = None,
        strategy: ContextStrategy | None = None,
    ) -> ContextWindow:
        resolved_strategy = strategy or self.default_strategy
        if resolved_strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy: {resolved_strategy!r}")

        prompt = (prompt or "").strip() or None
        prompt_message = Message.user(prompt) if prompt else None
        prompt_tokens = (
            self.counter.count(f"### User:\n{prompt}\n\n### Assistant:") if prompt else 0
        )
        system_tokens = (
            self.counter.count(f"### System:\n{system_instructions}") if system_instructions else 0
        )
        weighted = [
            message.model_copy(update={"tokens": self._cost(message)}) for message in history
        ]

        working = list(weighted)
        kept = working
        current_summary = (summary or "").strip() or None
        dropped_total = 0
        max_tokens, reserved = self.budget.resolve(
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
        )
        usable = max_tokens - reserved
        if system_tokens + prompt_tokens > usable:
            raise ContextOverflowError(
                "the system instructions and prompt do not fit the context window",
                session_id=session_id,
                max_context_tokens=max_tokens,
                reserved_output_tokens=reserved,
                usable_tokens=usable,
                fixed_tokens=system_tokens + prompt_tokens,
            )
        current_summary = self._fit_summary(current_summary, usable - system_tokens - prompt_tokens)
        budget = self.budget.budget(
            system_tokens=system_tokens,
            summary_tokens=self.counter.count(format_summary(current_summary)),
            prompt_tokens=prompt_tokens,
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
        )

        for _ in range(MAX_SUMMARY_ROUNDS):
            plan = self.budget.fit_history(working, budget.available_for_history)
            kept = plan.kept
            if not plan.dropped:
                break
            dropped_total += len(plan.dropped)
            if resolved_strategy == "error":
                raise ContextOverflowError(
                    "the conversation does not fit the context window",
                    session_id=session_id,
                    max_context_tokens=budget.max_context_tokens,
                    available_for_history=budget.available_for_history,
                    required_history_tokens=sum(message.tokens for message in working),
                )
            if resolved_strategy == "drop_oldest":
                break
            current_summary = merge_summary(current_summary, plan.dropped, self.summariser)
            current_summary = self._fit_summary(
                current_summary, usable - system_tokens - prompt_tokens
            )
            working = plan.kept
            budget = self.budget.budget(
                system_tokens=system_tokens,
                summary_tokens=self.counter.count(format_summary(current_summary)),
                prompt_tokens=prompt_tokens,
                max_context_tokens=max_context_tokens,
                reserved_output_tokens=reserved_output_tokens,
            )
        else:
            plan = self.budget.fit_history(working, budget.available_for_history)
            kept = plan.kept
            dropped_total += len(plan.dropped)

        summary_block = format_summary(current_summary)
        summary_tokens = self.counter.count(summary_block) if summary_block else 0
        history_tokens = sum(message.tokens for message in kept)
        total = system_tokens + summary_tokens + history_tokens + prompt_tokens
        usable = budget.max_context_tokens - budget.reserved_output_tokens

        return ContextWindow(
            session_id=session_id,
            prompt=render_prompt(
                system_instructions=system_instructions,
                summary=current_summary,
                messages=kept,
                prompt=prompt,
            ),
            system_instructions=system_instructions,
            summary=current_summary,
            messages=kept,
            prompt_message=prompt_message,
            usage=TokenUsage(
                max_context_tokens=budget.max_context_tokens,
                reserved_output_tokens=budget.reserved_output_tokens,
                system_tokens=system_tokens,
                summary_tokens=summary_tokens,
                history_tokens=history_tokens,
                prompt_tokens=prompt_tokens,
                total_tokens=total,
                available_for_history=budget.available_for_history,
                remaining_tokens=max(0, usable - total),
                dropped_messages=dropped_total,
                estimated=bool(getattr(self.counter, "estimated", True)),
            ),
            strategy=resolved_strategy,
            summarised=bool(current_summary) and current_summary != (summary or "").strip(),
            truncated=dropped_total > 0,
        )
