"""MemoryManager: the single entry point for persistent memory operations.

It composes the store, retriever and summariser, owns validation, expiration
policy and the per-owner settings checks. Every operation is scoped by
``owner_id``; another owner's memory raises ``MemoryNotFoundError`` exactly as
a missing one would.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from mie.core.exceptions import MemoryDisabledError, MemoryNotFoundError
from mie.memory.retriever import MemoryRetriever, RankingWeights
from mie.memory.schemas import (
    CATEGORIES,
    SESSION_SCOPED_CATEGORIES,
    MemoryCategory,
    MemoryQuery,
    MemoryRecord,
    MemorySettings,
    MemoryStats,
    RetrievalResult,
    SessionSummaryResult,
    compute_expires_at,
    ensure_utc,
    utc_now,
    validate_memory_content,
    validate_owner_id,
    validate_session_id,
    validate_tags,
)
from mie.memory.store import UNSET, MemoryStore, SQLiteMemoryStore, category_counts
from mie.memory.summarise import MemorySummarizer

_SETTINGS_FIELDS = frozenset(
    {
        "enabled",
        "disabled_categories",
        "short_term_ttl_hours",
        "long_term_ttl_hours",
        "preference_ttl_hours",
        "project_ttl_hours",
        "knowledge_ttl_hours",
        "summary_ttl_hours",
        "max_memories",
        "summarise_sessions",
    }
)


class MemoryManager:
    """Create, retrieve, update, summarise and forget memories with explicit controls."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        clock=None,
        weights: RankingWeights | None = None,
    ) -> None:
        self.store = store
        self.clock = clock or utc_now
        self.retriever = MemoryRetriever(store, clock=self.clock, weights=weights)
        self.summarizer = MemorySummarizer(store, clock=self.clock)

    @classmethod
    def from_settings(cls, settings: Any, *, clock=None, weights=None) -> MemoryManager:
        return cls(
            SQLiteMemoryStore(settings.memory_database_path),
            clock=clock,
            weights=weights,
        )

    def _now(self) -> datetime:
        return ensure_utc(self.clock())

    # ------------------------------------------------------------------ create / read
    def remember(
        self,
        owner_id: str,
        content: str,
        *,
        category: MemoryCategory = "long_term",
        session_id: str | None = None,
        importance: float = 0.5,
        source: str = "user",
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        pinned: bool = False,
    ) -> MemoryRecord:
        owner = validate_owner_id(owner_id)
        if category not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}")
        settings = self.store.get_settings(owner)
        if not settings.enabled:
            raise MemoryDisabledError("Memory is disabled for this owner", owner_id=owner)
        if category in settings.disabled_categories:
            raise MemoryDisabledError(
                f"Memory category '{category}' is disabled for this owner",
                owner_id=owner,
                category=category,
            )
        session = validate_session_id(session_id)
        if category in SESSION_SCOPED_CATEGORIES and session is None:
            raise ValueError(f"category '{category}' requires a session_id")
        now = self._now()
        record = MemoryRecord(
            id=f"mem_{uuid.uuid4().hex}",
            owner_id=owner,
            session_id=session,
            category=category,
            content=validate_memory_content(content),
            importance=importance,
            source=source,
            tags=validate_tags(tags),
            metadata=metadata or {},
            pinned=pinned,
            created_at=now,
            updated_at=now,
            expires_at=compute_expires_at(
                settings,
                category,
                created_at=now,
                explicit_expires_at=expires_at,
                pinned=pinned,
            ),
        )
        self.store.delete_expired(owner, now=now)
        return self.store.create(record, max_memories=settings.max_memories)

    def get(self, owner_id: str, memory_id: str) -> MemoryRecord:
        owner = validate_owner_id(owner_id)
        record = self.store.get(owner, memory_id)
        if record is None:
            raise MemoryNotFoundError("Memory not found", memory_id=memory_id)
        return record

    def list_memories(
        self,
        owner_id: str,
        *,
        category: str | None = None,
        session_id: Any = UNSET,
        tag: str | None = None,
        include_expired: bool = False,
        limit: int | None = 100,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        owner = validate_owner_id(owner_id)
        return self.store.list_memories(
            owner,
            category=category,
            session_id=session_id,
            tags=[tag] if tag else None,
            include_expired=include_expired,
            now=self._now(),
            limit=limit,
            offset=max(0, offset),
        )

    # ------------------------------------------------------------------ update / delete
    def update(
        self,
        owner_id: str,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        session_id: Any = UNSET,
        importance: float | None = None,
        source: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        expires_at: Any = UNSET,
        pinned: bool | None = None,
    ) -> MemoryRecord:
        owner = validate_owner_id(owner_id)
        existing = self.store.get(owner, memory_id)
        if existing is None:
            raise MemoryNotFoundError("Memory not found", memory_id=memory_id)
        settings = self.store.get_settings(owner)
        now = self._now()

        new_category = category if category is not None else existing.category
        if new_category not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}")
        if new_category != existing.category and not settings.allows(new_category):
            raise MemoryDisabledError(
                f"Memory category '{new_category}' is disabled for this owner",
                owner_id=owner,
                category=new_category,
            )
        new_session = (
            existing.session_id if session_id is UNSET else validate_session_id(session_id)
        )
        if new_category in SESSION_SCOPED_CATEGORIES and new_session is None:
            raise ValueError(f"category '{new_category}' requires a session_id")
        new_pinned = existing.pinned if pinned is None else pinned
        new_content = validate_memory_content(content) if content is not None else existing.content

        if expires_at is not UNSET:
            if expires_at is None:
                new_expires = None
            else:
                new_expires = compute_expires_at(
                    settings,
                    new_category,
                    created_at=now,
                    explicit_expires_at=expires_at,
                    pinned=new_pinned,
                )
        elif new_category != existing.category or new_pinned != existing.pinned:
            new_expires = compute_expires_at(
                settings,
                new_category,
                created_at=now,
                explicit_expires_at=None,
                pinned=new_pinned,
            )
        else:
            new_expires = existing.expires_at

        updated = MemoryRecord(
            id=existing.id,
            owner_id=owner,
            session_id=new_session,
            category=new_category,
            content=new_content,
            importance=existing.importance if importance is None else importance,
            source=existing.source if source is None else source,
            tags=existing.tags if tags is None else validate_tags(tags),
            metadata=existing.metadata if metadata is None else metadata,
            pinned=new_pinned,
            created_at=existing.created_at,
            updated_at=now,
            last_accessed_at=existing.last_accessed_at,
            access_count=existing.access_count,
            expires_at=new_expires,
        )
        return self.store.update(updated)

    def forget(self, owner_id: str, memory_id: str) -> None:
        owner = validate_owner_id(owner_id)
        if not self.store.delete(owner, memory_id):
            raise MemoryNotFoundError("Memory not found", memory_id=memory_id)

    def forget_many(
        self,
        owner_id: str,
        *,
        category: str | None = None,
        session_id: Any = UNSET,
        tag: str | None = None,
        expired_only: bool = False,
    ) -> int:
        owner = validate_owner_id(owner_id)
        return self.store.delete_matching(
            owner,
            category=category,
            session_id=session_id,
            tags=[tag] if tag else None,
            expired_only=expired_only,
            now=self._now(),
        )

    def expire(self, owner_id: str | None = None, *, now: datetime | None = None) -> int:
        """Delete memories whose expiry has passed; returns how many were removed."""
        moment = ensure_utc(now) if now is not None else self._now()
        owner = validate_owner_id(owner_id) if owner_id is not None else None
        return self.store.delete_expired(owner, now=moment)

    # ------------------------------------------------------------------ retrieval
    def retrieve(
        self,
        owner_id: str,
        query: str = "",
        *,
        session_id: str | None = None,
        categories: list[str] | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.01,
        record_access: bool = True,
    ) -> RetrievalResult:
        owner = validate_owner_id(owner_id)
        parsed = MemoryQuery(
            query=query,
            session_id=session_id,
            categories=categories if categories is not None else None,
            tags=tags,
            limit=limit,
            min_score=min_score,
        )
        return self.retriever.retrieve(
            owner,
            parsed.query,
            session_id=parsed.session_id,
            categories=list(parsed.categories) if parsed.categories is not None else None,
            tags=parsed.tags,
            limit=parsed.limit,
            min_score=parsed.min_score,
            record_access=record_access,
        )

    # ------------------------------------------------------------------ settings / stats
    def settings(self, owner_id: str) -> MemorySettings:
        return self.store.get_settings(validate_owner_id(owner_id))

    def update_settings(self, owner_id: str, **changes: Any) -> MemorySettings:
        owner = validate_owner_id(owner_id)
        unknown = sorted(set(changes) - _SETTINGS_FIELDS)
        if unknown:
            raise ValueError(f"Unknown memory setting(s): {', '.join(unknown)}")
        current = self.store.get_settings(owner)
        merged = current.model_dump()
        merged.update(changes)
        merged["owner_id"] = owner
        merged["updated_at"] = self._now()
        updated = MemorySettings.model_validate(merged)
        return self.store.save_settings(updated)

    def stats(self, owner_id: str) -> MemoryStats:
        owner = validate_owner_id(owner_id)
        now = self._now()
        records = self.store.list_memories(owner, include_expired=True, now=now)
        expired = sum(1 for record in records if record.is_expired(now))
        return MemoryStats(
            owner_id=owner,
            enabled=self.store.get_settings(owner).enabled,
            total=len(records),
            active=len(records) - expired,
            expired=expired,
            pinned=sum(1 for record in records if record.pinned),
            by_category=category_counts(records),
        )

    # ------------------------------------------------------------------ summarisation
    def summarise_session(
        self,
        owner_id: str,
        session_id: str,
        *,
        max_chars: int = 1000,
        persist: bool = True,
        forget_sources: bool = False,
        categories: list[str] | None = None,
    ) -> SessionSummaryResult:
        return self.summarizer.summarise_session(
            owner_id,
            session_id,
            max_chars=max_chars,
            persist=persist,
            forget_sources=forget_sources,
            categories=categories,
        )
