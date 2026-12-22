"""Token budget allocation for one context window.

The budget is deliberately simple and explicit: the context window minus the
tokens reserved for the answer leaves a pool; the system instructions, a
summary block and the user prompt are paid first, and whatever remains can hold
recent history. History is filled newest-first so the most recent turns are the
last thing to be dropped.
"""

from __future__ import annotations

from mie.context.schemas import HistoryPlan, Message, TokenBudget
from mie.core.exceptions import ContextOverflowError

DEFAULT_CONTEXT_TOKENS = 4096
DEFAULT_RESERVED_OUTPUT_TOKENS = 512


class TokenBudgetManager:
    """Decides how many tokens of a context window each part may spend."""

    def __init__(
        self,
        *,
        max_context_tokens: int = DEFAULT_CONTEXT_TOKENS,
        reserved_output_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS,
    ) -> None:
        self._check_limits(max_context_tokens, reserved_output_tokens)
        self.max_context_tokens = max_context_tokens
        self.reserved_output_tokens = reserved_output_tokens

    @staticmethod
    def _check_limits(max_context_tokens: int, reserved_output_tokens: int) -> None:
        if max_context_tokens < 128:
            raise ValueError("max_context_tokens must be at least 128")
        if reserved_output_tokens < 0:
            raise ValueError("reserved_output_tokens must not be negative")
        if reserved_output_tokens >= max_context_tokens:
            raise ValueError("reserved_output_tokens must be smaller than max_context_tokens")

    def resolve(
        self,
        *,
        max_context_tokens: int | None = None,
        reserved_output_tokens: int | None = None,
    ) -> tuple[int, int]:
        """Overrides from a session win; the defaults stay if they are absent."""
        max_tokens = self.max_context_tokens if max_context_tokens is None else max_context_tokens
        reserved = (
            self.reserved_output_tokens
            if reserved_output_tokens is None
            else reserved_output_tokens
        )
        self._check_limits(max_tokens, reserved)
        return max_tokens, reserved

    def budget(
        self,
        *,
        system_tokens: int = 0,
        summary_tokens: int = 0,
        prompt_tokens: int = 0,
        max_context_tokens: int | None = None,
        reserved_output_tokens: int | None = None,
    ) -> TokenBudget:
        """Split the usable window between fixed content and history."""
        max_tokens, reserved = self.resolve(
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
        )
        usable = max_tokens - reserved
        fixed = max(0, system_tokens) + max(0, summary_tokens) + max(0, prompt_tokens)
        if fixed > usable:
            raise ContextOverflowError(
                "the system instructions, summary and prompt do not fit the context window",
                max_context_tokens=max_tokens,
                reserved_output_tokens=reserved,
                usable_tokens=usable,
                fixed_tokens=fixed,
            )
        return TokenBudget(
            max_context_tokens=max_tokens,
            reserved_output_tokens=reserved,
            system_tokens=max(0, system_tokens),
            summary_tokens=max(0, summary_tokens),
            prompt_tokens=max(0, prompt_tokens),
            available_for_history=usable - fixed,
        )

    def fit_history(self, messages: list[Message], available_tokens: int) -> HistoryPlan:
        """Keep the newest contiguous run of messages that fits, drop the rest."""
        if available_tokens <= 0:
            return HistoryPlan(kept=[], dropped=list(messages), tokens=0)
        kept: list[Message] = []
        tokens = 0
        index = len(messages)
        while index > 0:
            candidate = messages[index - 1]
            cost = max(0, candidate.tokens)
            if tokens + cost > available_tokens:
                break
            kept.insert(0, candidate)
            tokens += cost
            index -= 1
        return HistoryPlan(kept=kept, dropped=messages[:index], tokens=tokens)
