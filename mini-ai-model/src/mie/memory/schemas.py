"""Typed models for persistent memory: records, settings, queries and hits.

These types are the public vocabulary of the memory system. Validation lives
here so a malformed owner, category or timestamp can never reach storage.

Isolation model:
- ``owner_id`` is mandatory and is the user boundary. Every read, update and
  delete is scoped by it; another owner's memory is indistinguishable from a
  missing one.
- ``session_id`` is optional on a memory. ``None`` means the memory is
  owner-wide (visible in every session of that owner). A non-null value ties
  the memory to that one session; it is never visible from another session.
- ``short_term`` and ``summary`` memories are session-scoped by definition and
  must always carry a ``session_id``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MemoryCategory = Literal["short_term", "long_term", "preference", "project", "knowledge", "summary"]
MemorySource = Literal["user", "assistant", "system", "import"]

CATEGORIES: tuple[str, ...] = (
    "short_term",
    "long_term",
    "preference",
    "project",
    "knowledge",
    "summary",
)
#: Categories that only ever exist inside one session.
SESSION_SCOPED_CATEGORIES: frozenset[str] = frozenset({"short_term", "summary"})

MAX_OWNER_LENGTH = 128
MAX_SESSION_ID_LENGTH = 64
MAX_MEMORY_CHARS = 50_000
MAX_QUERY_CHARS = 2_000
MAX_TAG_LENGTH = 64
MAX_TAGS = 32

DEFAULT_TTL_HOURS: dict[str, float | None] = {
    "short_term": 24.0,
    "long_term": None,
    "preference": None,
    "project": None,
    "knowledge": None,
    "summary": None,
}


def utc_now() -> datetime:
    return datetime.now(UTC)


def ensure_utc(value: datetime) -> datetime:
    """Treat naive timestamps as UTC and normalise every timestamp to UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def validate_owner_id(value: str) -> str:
    owner = value.strip()
    if not owner:
        raise ValueError("owner_id must not be empty")
    if len(owner) > MAX_OWNER_LENGTH:
        raise ValueError(f"owner_id must be at most {MAX_OWNER_LENGTH} characters")
    if any(ord(ch) < 32 or ch in "\x7f" for ch in owner):
        raise ValueError("owner_id must not contain control characters")
    return owner


def validate_session_id(value: str | None) -> str | None:
    if value is None:
        return None
    session = value.strip()
    if not session:
        raise ValueError("session_id must not be empty when provided")
    if len(session) > MAX_SESSION_ID_LENGTH:
        raise ValueError(f"session_id must be at most {MAX_SESSION_ID_LENGTH} characters")
    if any(ord(ch) < 32 or ch in "\x7f" for ch in session):
        raise ValueError("session_id must not contain control characters")
    return session


def validate_memory_content(value: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError("content must not be empty")
    if len(text) > MAX_MEMORY_CHARS:
        raise ValueError(f"content must be at most {MAX_MEMORY_CHARS} characters")
    return text


def validate_tags(value: list[str] | None) -> list[str]:
    if value is None:
        return []
    tags: list[str] = []
    for raw in value:
        tag = raw.strip().lower()
        if not tag:
            raise ValueError("tags must not be empty")
        if len(tag) > MAX_TAG_LENGTH:
            raise ValueError(f"tag must be at most {MAX_TAG_LENGTH} characters")
        if tag not in tags:
            tags.append(tag)
    if len(tags) > MAX_TAGS:
        raise ValueError(f"at most {MAX_TAGS} tags are allowed")
    return tags


def compute_expires_at(
    settings: MemorySettings,
    category: str,
    *,
    created_at: datetime,
    explicit_expires_at: datetime | None = None,
    pinned: bool = False,
) -> datetime | None:
    """Resolve one memory's expiry from an explicit value or the owner's policy.

    An explicit ``expires_at`` always wins, even on a pinned memory. Otherwise
    a pinned memory never expires, and an unpinned one follows the TTL for its
    category (``None`` means it does not expire).
    """
    if explicit_expires_at is not None:
        return ensure_utc(explicit_expires_at)
    if pinned:
        return None
    ttl_hours = settings.ttl_for(category)
    if ttl_hours is None:
        return None
    return ensure_utc(created_at) + timedelta(hours=ttl_hours)


class MemoryRecord(BaseModel):
    """One stored memory."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=8, max_length=64)
    owner_id: str
    session_id: str | None = None
    category: MemoryCategory = "long_term"
    content: str = Field(min_length=1, max_length=MAX_MEMORY_CHARS)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    source: MemorySource = "user"
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    pinned: bool = False
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    last_accessed_at: datetime | None = None
    access_count: int = Field(default=0, ge=0)
    expires_at: datetime | None = None

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("session_id")
    @classmethod
    def _session(cls, value: str | None) -> str | None:
        return validate_session_id(value)

    @field_validator("content")
    @classmethod
    def _content(cls, value: str) -> str:
        return validate_memory_content(value)

    @field_validator("tags")
    @classmethod
    def _tags(cls, value: list[str]) -> list[str]:
        return validate_tags(value)

    @field_validator("created_at", "updated_at", "last_accessed_at", "expires_at")
    @classmethod
    def _timestamps(cls, value: datetime | None) -> datetime | None:
        return ensure_utc(value) if value is not None else None

    def is_expired(self, now: datetime | None = None) -> bool:
        """True when an expiry is set and has been reached."""
        if self.expires_at is None:
            return False
        return ensure_utc(now or utc_now()) >= self.expires_at

    @property
    def is_session_scoped(self) -> bool:
        return self.category in SESSION_SCOPED_CATEGORIES


class MemorySettings(BaseModel):
    """Per-owner, user-controlled memory behaviour, persisted in SQLite.

    ``enabled=False`` stops MIE from storing or using any memory for the owner
    without deleting what is already stored. ``disabled_categories`` refuses
    new memories in those categories and hides them from retrieval.
    """

    owner_id: str
    enabled: bool = True
    disabled_categories: list[MemoryCategory] = Field(default_factory=list)
    short_term_ttl_hours: float | None = Field(default=24.0, gt=0.0)
    long_term_ttl_hours: float | None = Field(default=None, gt=0.0)
    preference_ttl_hours: float | None = Field(default=None, gt=0.0)
    project_ttl_hours: float | None = Field(default=None, gt=0.0)
    knowledge_ttl_hours: float | None = Field(default=None, gt=0.0)
    summary_ttl_hours: float | None = Field(default=None, gt=0.0)
    max_memories: int = Field(default=10_000, ge=1, le=1_000_000)
    summarise_sessions: bool = True
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("updated_at")
    @classmethod
    def _updated(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("disabled_categories")
    @classmethod
    def _disabled(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))

    def ttl_for(self, category: str) -> float | None:
        """TTL in hours for a category, or ``None`` when it never auto-expires."""
        if category not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}")
        return getattr(self, f"{category}_ttl_hours")

    def allows(self, category: str) -> bool:
        return self.enabled and category not in self.disabled_categories


class MemoryQuery(BaseModel):
    """Parameters for one retrieval request."""

    query: str = Field(default="", max_length=MAX_QUERY_CHARS)
    session_id: str | None = None
    categories: list[MemoryCategory] | None = None
    tags: list[str] | None = None
    limit: int = Field(default=10, ge=1, le=100)
    min_score: float = Field(default=0.01, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def _query(cls, value: str) -> str:
        return value.strip()

    @field_validator("session_id")
    @classmethod
    def _session(cls, value: str | None) -> str | None:
        return validate_session_id(value)

    @field_validator("tags")
    @classmethod
    def _tags(cls, value: list[str] | None) -> list[str] | None:
        return validate_tags(value) if value is not None else None


class MemoryHit(BaseModel):
    """One retrieved memory with its score, terms and explanation."""

    model_config = ConfigDict(frozen=True)

    memory: MemoryRecord
    score: float = Field(ge=0.0, le=1.0)
    matched_terms: list[str] = Field(default_factory=list)
    breakdown: dict[str, float] = Field(default_factory=dict)
    explanation: str = ""


class RetrievalResult(BaseModel):
    """Ordered retrieval outcome. ``found`` is False whenever nothing stored matched."""

    owner_id: str
    query: str = ""
    session_id: str | None = None
    enabled: bool = True
    found: bool = False
    hits: list[MemoryHit] = Field(default_factory=list)
    candidates: int = Field(default=0, ge=0)
    note: str | None = None

    @property
    def memories(self) -> list[MemoryRecord]:
        return [hit.memory for hit in self.hits]

    def context_text(self, *, max_chars: int | None = None) -> str:
        """Stored-only context block; empty when nothing matched.

        Every line is the verbatim content of a stored memory with its id and
        category, so a caller can cite what MIE actually remembers and never
        present an invented memory as recalled.
        """
        if not self.hits:
            return ""
        lines = [
            f"[{hit.memory.category}] ({hit.memory.id}) {hit.memory.content}" for hit in self.hits
        ]
        text = "\n".join(lines)
        if max_chars is not None and len(text) > max_chars:
            cut = text[: max(0, max_chars - 1)]
            if " " in cut:
                cut = cut.rsplit(" ", 1)[0]
            text = cut + "…"
        return text


class MemoryStats(BaseModel):
    """Per-owner memory counts."""

    owner_id: str
    enabled: bool
    total: int = Field(ge=0)
    active: int = Field(ge=0)
    expired: int = Field(ge=0)
    pinned: int = Field(ge=0)
    by_category: dict[str, int] = Field(default_factory=dict)


class SessionSummaryResult(BaseModel):
    """Outcome of summarising one session's stored memories."""

    owner_id: str
    session_id: str
    summary: MemoryRecord | None = None
    summary_text: str = ""
    source_ids: list[str] = Field(default_factory=list)
    sources_count: int = Field(ge=0)
    forgotten_sources: int = Field(default=0, ge=0)
