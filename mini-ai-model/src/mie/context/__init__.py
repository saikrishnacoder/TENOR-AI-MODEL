"""Conversation context: sessions, history, budgets, windows and summaries."""

from __future__ import annotations

from mie.context.budget import TokenBudgetManager
from mie.context.builder import ContextBuilder, render_prompt
from mie.context.conversation import ConversationManager
from mie.context.schemas import (
    ChatChunk,
    ChatResult,
    ContextWindow,
    HistoryPlan,
    Message,
    Session,
    TokenBudget,
    TokenUsage,
)
from mie.context.session_manager import SessionManager
from mie.context.store import SessionStore, SQLiteSessionStore
from mie.context.summarise import extractive_summary, merge_summary
from mie.context.tokens import (
    HeuristicTokenCounter,
    TokenCounter,
    apply_token_counts,
    count_messages,
)

__all__ = [
    "ChatChunk",
    "ChatResult",
    "ContextBuilder",
    "ContextWindow",
    "HeuristicTokenCounter",
    "HistoryPlan",
    "Message",
    "Session",
    "SessionManager",
    "SessionStore",
    "SQLiteSessionStore",
    "TokenBudget",
    "TokenBudgetManager",
    "TokenCounter",
    "TokenUsage",
    "ConversationManager",
    "apply_token_counts",
    "count_messages",
    "extractive_summary",
    "merge_summary",
    "render_prompt",
]
