"""Typed models for sessions, messages, token budgets and context windows.

These types are the public vocabulary of the context system: the SQLite store,
the session and conversation managers, the REST API and the tests all exchange
them. Validation happens here so a malformed owner, role or message can never
reach storage.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Role = Literal["system", "user", "assistant"]
Strategy = Literal["drop_oldest", "summarise", "error"]

ROLE_VALUES: tuple[str, ...] = ("system", "user", "assistant")
STRATEGIES: tuple[str, ...] = ("drop_oldest", "summarise", "error")
MAX_OWNER_LENGTH = 128
MAX_TITLE_LENGTH = 200
MAX_SYSTEM_INSTRUCTIONS = 20_000
MAX_MESSAGE_CHARS = 200_000
MAX_SUMMARY_CHARS = 8_000


def utc_now() -> datetime:
    return datetime.now(UTC)


def validate_owner_id(value: str) -> str:
    """Owner ids are short, printable identifiers; they are the isolation key."""
    owner = value.strip()
    if not owner:
        raise ValueError("owner_id must not be empty")
    if len(owner) > MAX_OWNER_LENGTH:
        raise ValueError(f"owner_id must be at most {MAX_OWNER_LENGTH} characters")
    if any(ord(ch) < 32 or ch in "\x7f" for ch in owner):
        raise ValueError("owner_id must not contain control characters")
    return owner


def validate_message_text(value: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError("content must not be empty")
    if len(text) > MAX_MESSAGE_CHARS:
        raise ValueError(f"content must be at most {MAX_MESSAGE_CHARS} characters")
    return text


class Message(BaseModel):
    """One conversation turn, persisted or about to be."""

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    session_id: str | None = None
    role: Role
    content: str = Field(min_length=1)
    tokens: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def _content(cls, value: str) -> str:
        return validate_message_text(value)

    @classmethod
    def user(cls, content: str, **kwargs: Any) -> Message:
        return cls(role="user", content=content, **kwargs)

    @classmethod
    def assistant(cls, content: str, **kwargs: Any) -> Message:
        return cls(role="assistant", content=content, **kwargs)


class Session(BaseModel):
    """A conversation session owned by exactly one owner."""

    session_id: str = Field(min_length=8, max_length=64)
    owner_id: str
    title: str | None = None
    system_instructions: str | None = None
    strategy: Strategy = "summarise"
    max_context_tokens: int | None = Field(default=None, ge=128, le=1_048_576)
    reserved_output_tokens: int | None = Field(default=None, ge=0, le=1_048_576)
    summary: str | None = None
    summary_upto_id: int = 0
    message_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("title")
    @classmethod
    def _title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        title = value.strip()
        if len(title) > MAX_TITLE_LENGTH:
            raise ValueError(f"title must be at most {MAX_TITLE_LENGTH} characters")
        return title or None

    @field_validator("system_instructions")
    @classmethod
    def _instructions(cls, value: str | None) -> str | None:
        if value is None:
            return None
        instructions = value.strip()
        if len(instructions) > MAX_SYSTEM_INSTRUCTIONS:
            raise ValueError(
                f"system_instructions must be at most {MAX_SYSTEM_INSTRUCTIONS} characters"
            )
        return instructions or None

    @field_validator("summary")
    @classmethod
    def _summary(cls, value: str | None) -> str | None:
        if value is None:
            return None
        summary = value.strip()
        if len(summary) > MAX_SUMMARY_CHARS:
            summary = summary[:MAX_SUMMARY_CHARS]
        return summary or None


class TokenBudget(BaseModel):
    """What a single context window may spend, in tokens."""

    max_context_tokens: int = Field(gt=0)
    reserved_output_tokens: int = Field(ge=0)
    system_tokens: int = Field(default=0, ge=0)
    summary_tokens: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    available_for_history: int = Field(default=0, ge=0)

    @property
    def fixed_tokens(self) -> int:
        return self.system_tokens + self.summary_tokens + self.prompt_tokens


class HistoryPlan(BaseModel):
    """The fit result for a list of history messages."""

    kept: list[Message] = Field(default_factory=list)
    dropped: list[Message] = Field(default_factory=list)
    tokens: int = Field(default=0, ge=0)


class TokenUsage(BaseModel):
    """Accounting for one built context window."""

    max_context_tokens: int = Field(gt=0)
    reserved_output_tokens: int = Field(ge=0)
    system_tokens: int = Field(ge=0)
    summary_tokens: int = Field(ge=0)
    history_tokens: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    available_for_history: int = Field(ge=0)
    remaining_tokens: int = Field(ge=0)
    dropped_messages: int = Field(ge=0)
    estimated: bool = True


class ContextWindow(BaseModel):
    """Everything one generation call may see, plus how the budget was spent."""

    session_id: str
    prompt: str
    system_instructions: str | None = None
    summary: str | None = None
    messages: list[Message] = Field(default_factory=list)
    prompt_message: Message | None = None
    usage: TokenUsage
    strategy: Strategy
    summarised: bool = False
    truncated: bool = False


class ChatResult(BaseModel):
    """One completed conversation turn: the reply and the context behind it."""

    session_id: str
    reply: Message
    context: ContextWindow


class ChatChunk(BaseModel):
    """One streamed piece of a conversation turn; the last one carries the result."""

    delta: str = ""
    done: bool = False
    result: ChatResult | None = None
