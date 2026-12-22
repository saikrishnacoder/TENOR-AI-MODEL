"""Persistent memory storage.

``MemoryStore`` is the storage contract and ``SQLiteMemoryStore`` is the
shipped implementation: one SQLite file holding memories and each owner's
memory settings. Every query is scoped by ``owner_id``; nothing in this module
returns another owner's rows.

The sentinel ``UNSET`` distinguishes "do not filter by session" from
``session_id=None`` ("only owner-wide, non-session memories").
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from mie.core.exceptions import MemoryLimitError, MemoryNotFoundError, MemoryStoreError
from mie.memory.schemas import (
    CATEGORIES,
    MemoryCategory,
    MemoryRecord,
    MemorySettings,
    ensure_utc,
    utc_now,
    validate_owner_id,
    validate_session_id,
)


class _Unset:
    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return "UNSET"


UNSET: Any = _Unset()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    session_id TEXT,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    importance REAL NOT NULL,
    source TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    pinned INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_accessed_at TEXT,
    access_count INTEGER NOT NULL DEFAULT 0,
    expires_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_owner ON memories(owner_id, category);
CREATE INDEX IF NOT EXISTS idx_memories_owner_session ON memories(owner_id, session_id);
CREATE INDEX IF NOT EXISTS idx_memories_expires ON memories(expires_at);
CREATE TABLE IF NOT EXISTS memory_settings (
    owner_id TEXT PRIMARY KEY,
    settings_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class MemoryStore(Protocol):
    """Storage contract for the persistent memory engine."""

    def create(self, record: MemoryRecord, *, max_memories: int | None = None) -> MemoryRecord: ...

    def get(self, owner_id: str, memory_id: str) -> MemoryRecord | None: ...

    def list_memories(
        self,
        owner_id: str,
        *,
        category: str | None = None,
        session_id: Any = UNSET,
        tags: Sequence[str] | None = None,
        include_expired: bool = False,
        now: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[MemoryRecord]: ...

    def update(self, record: MemoryRecord) -> MemoryRecord: ...

    def delete(self, owner_id: str, memory_id: str) -> bool: ...

    def delete_matching(
        self,
        owner_id: str,
        *,
        category: str | None = None,
        session_id: Any = UNSET,
        tags: Sequence[str] | None = None,
        ids: Sequence[str] | None = None,
        expired_only: bool = False,
        now: datetime | None = None,
    ) -> int: ...

    def delete_expired(
        self, owner_id: str | None = None, *, now: datetime | None = None
    ) -> int: ...

    def record_access(self, owner_id: str, memory_ids: Sequence[str], now: datetime) -> None: ...

    def get_settings(self, owner_id: str) -> MemorySettings: ...

    def save_settings(self, settings: MemorySettings) -> MemorySettings: ...


def _dt(value: datetime | None) -> str | None:
    return ensure_utc(value).isoformat() if value is not None else None


def _parse_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
    try:
        tags = json.loads(row["tags_json"])
        metadata = json.loads(row["metadata_json"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise MemoryStoreError("Stored memory metadata is corrupt", memory_id=row["id"]) from exc
    return MemoryRecord(
        id=row["id"],
        owner_id=row["owner_id"],
        session_id=row["session_id"],
        category=row["category"],
        content=row["content"],
        importance=row["importance"],
        source=row["source"],
        tags=tags,
        metadata=metadata,
        pinned=bool(row["pinned"]),
        created_at=_parse_dt(row["created_at"]),
        updated_at=_parse_dt(row["updated_at"]),
        last_accessed_at=_parse_dt(row["last_accessed_at"]),
        access_count=row["access_count"],
        expires_at=_parse_dt(row["expires_at"]),
    )


def _has_tags(record: MemoryRecord, required: Sequence[str]) -> bool:
    if not required:
        return True
    wanted = {tag.strip().lower() for tag in required}
    return wanted.issubset(set(record.tags))


def _not_expired(record: MemoryRecord, now: datetime) -> bool:
    return record.expires_at is None or record.expires_at > now


class SQLiteMemoryStore:
    """SQLite-backed memory store: one file, thread-safe per call."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, timeout=5.0)
            conn.row_factory = sqlite3.Row
            return conn
        except (OSError, sqlite3.Error) as exc:
            raise MemoryStoreError(f"Cannot open memory store at {self.path}") from exc

    def initialize(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            try:
                conn.executescript(_SCHEMA)
                conn.commit()
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to initialise the memory store") from exc

    # ------------------------------------------------------------------ memories
    def create(self, record: MemoryRecord, *, max_memories: int | None = None) -> MemoryRecord:
        with self._lock, closing(self._connect()) as conn:
            try:
                with conn:
                    if max_memories is not None:
                        count = conn.execute(
                            "SELECT COUNT(*) FROM memories WHERE owner_id = ?",
                            (record.owner_id,),
                        ).fetchone()[0]
                        if count >= max_memories:
                            raise MemoryLimitError(
                                f"Memory limit of {max_memories} reached; forget something first",
                                owner_id=record.owner_id,
                                max_memories=max_memories,
                            )
                    conn.execute(
                        """
                        INSERT INTO memories (
                            id, owner_id, session_id, category, content, importance, source,
                            tags_json, metadata_json, pinned, created_at, updated_at,
                            last_accessed_at, access_count, expires_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.id,
                            record.owner_id,
                            record.session_id,
                            record.category,
                            record.content,
                            record.importance,
                            record.source,
                            json.dumps(record.tags, ensure_ascii=False),
                            json.dumps(record.metadata, ensure_ascii=False),
                            int(record.pinned),
                            _dt(record.created_at),
                            _dt(record.updated_at),
                            _dt(record.last_accessed_at),
                            record.access_count,
                            _dt(record.expires_at),
                        ),
                    )
            except MemoryLimitError:
                raise
            except sqlite3.IntegrityError as exc:
                raise MemoryStoreError(
                    "A memory with this id already exists", id=record.id
                ) from exc
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to store memory") from exc
        return record

    def get(self, owner_id: str, memory_id: str) -> MemoryRecord | None:
        owner = validate_owner_id(owner_id)
        with self._lock, closing(self._connect()) as conn:
            try:
                row = conn.execute(
                    "SELECT * FROM memories WHERE id = ? AND owner_id = ?",
                    (memory_id, owner),
                ).fetchone()
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to read memory") from exc
        return _row_to_record(row) if row is not None else None

    def list_memories(
        self,
        owner_id: str,
        *,
        category: str | None = None,
        session_id: Any = UNSET,
        tags: Sequence[str] | None = None,
        include_expired: bool = False,
        now: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        owner = validate_owner_id(owner_id)
        if category is not None and category not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}")
        clauses = ["owner_id = ?"]
        params: list[Any] = [owner]
        if category is not None:
            clauses.append("category = ?")
            params.append(category)
        if session_id is not UNSET:
            normalized = validate_session_id(session_id)
            if normalized is None:
                clauses.append("session_id IS NULL")
            else:
                clauses.append("session_id = ?")
                params.append(normalized)
        sql = f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC, id"
        if limit is not None or offset:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit if limit is not None else -1, offset])
        with self._lock, closing(self._connect()) as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to list memories") from exc
        moment = ensure_utc(now) if now is not None else utc_now()
        records = [_row_to_record(row) for row in rows]
        if not include_expired:
            records = [record for record in records if _not_expired(record, moment)]
        if tags:
            records = [record for record in records if _has_tags(record, tags)]
        return records

    def update(self, record: MemoryRecord) -> MemoryRecord:
        with self._lock, closing(self._connect()) as conn:
            try:
                with conn:
                    cursor = conn.execute(
                        """
                        UPDATE memories SET
                            session_id = ?, category = ?, content = ?, importance = ?,
                            source = ?, tags_json = ?, metadata_json = ?, pinned = ?,
                            updated_at = ?, expires_at = ?
                        WHERE id = ? AND owner_id = ?
                        """,
                        (
                            record.session_id,
                            record.category,
                            record.content,
                            record.importance,
                            record.source,
                            json.dumps(record.tags, ensure_ascii=False),
                            json.dumps(record.metadata, ensure_ascii=False),
                            int(record.pinned),
                            _dt(record.updated_at),
                            _dt(record.expires_at),
                            record.id,
                            record.owner_id,
                        ),
                    )
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to update memory") from exc
            if cursor.rowcount == 0:
                raise MemoryNotFoundError("Memory not found", memory_id=record.id)
        return record

    def delete(self, owner_id: str, memory_id: str) -> bool:
        owner = validate_owner_id(owner_id)
        with self._lock, closing(self._connect()) as conn:
            try:
                with conn:
                    cursor = conn.execute(
                        "DELETE FROM memories WHERE id = ? AND owner_id = ?",
                        (memory_id, owner),
                    )
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to delete memory") from exc
            return cursor.rowcount > 0

    def delete_matching(
        self,
        owner_id: str,
        *,
        category: str | None = None,
        session_id: Any = UNSET,
        tags: Sequence[str] | None = None,
        ids: Sequence[str] | None = None,
        expired_only: bool = False,
        now: datetime | None = None,
    ) -> int:
        owner = validate_owner_id(owner_id)
        if ids is not None and not ids:
            return 0
        moment = ensure_utc(now) if now is not None else utc_now()
        matches = self.list_memories(
            owner,
            category=category,
            session_id=session_id,
            tags=tags,
            include_expired=True,
            now=moment,
        )
        if ids is not None:
            wanted = set(ids)
            matches = [record for record in matches if record.id in wanted]
        if expired_only:
            matches = [record for record in matches if record.is_expired(moment)]
        if not matches:
            return 0
        targets = [(record.id, owner) for record in matches]
        with self._lock, closing(self._connect()) as conn:
            try:
                with conn:
                    conn.executemany("DELETE FROM memories WHERE id = ? AND owner_id = ?", targets)
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to delete memories") from exc
        return len(targets)

    def delete_expired(self, owner_id: str | None = None, *, now: datetime | None = None) -> int:
        moment = ensure_utc(now) if now is not None else utc_now()
        stamp = moment.isoformat()
        with self._lock, closing(self._connect()) as conn:
            try:
                with conn:
                    if owner_id is None:
                        cursor = conn.execute(
                            "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                            (stamp,),
                        )
                    else:
                        owner = validate_owner_id(owner_id)
                        cursor = conn.execute(
                            "DELETE FROM memories WHERE owner_id = ? AND expires_at IS NOT NULL "
                            "AND expires_at <= ?",
                            (owner, stamp),
                        )
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to purge expired memories") from exc
            return cursor.rowcount

    def record_access(self, owner_id: str, memory_ids: Sequence[str], now: datetime) -> None:
        if not memory_ids:
            return
        owner = validate_owner_id(owner_id)
        placeholders = ",".join("?" for _ in memory_ids)
        with self._lock, closing(self._connect()) as conn:
            try:
                with conn:
                    conn.execute(
                        f"UPDATE memories SET access_count = access_count + 1, "
                        f"last_accessed_at = ? WHERE owner_id = ? AND id IN ({placeholders})",
                        [_dt(now), owner, *memory_ids],
                    )
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to record memory access") from exc

    # ------------------------------------------------------------------ settings
    def get_settings(self, owner_id: str) -> MemorySettings:
        owner = validate_owner_id(owner_id)
        with self._lock, closing(self._connect()) as conn:
            try:
                row = conn.execute(
                    "SELECT settings_json FROM memory_settings WHERE owner_id = ?", (owner,)
                ).fetchone()
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to read memory settings") from exc
        if row is None:
            return MemorySettings(owner_id=owner)
        try:
            payload = json.loads(row["settings_json"])
            payload["owner_id"] = owner
            return MemorySettings.model_validate(payload)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise MemoryStoreError("Stored memory settings are corrupt", owner_id=owner) from exc

    def save_settings(self, settings: MemorySettings) -> MemorySettings:
        payload = settings.model_dump(mode="json")
        with self._lock, closing(self._connect()) as conn:
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO memory_settings (owner_id, settings_json, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(owner_id) DO UPDATE SET
                            settings_json = excluded.settings_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            settings.owner_id,
                            json.dumps(payload, ensure_ascii=False),
                            _dt(settings.updated_at),
                        ),
                    )
            except sqlite3.Error as exc:
                raise MemoryStoreError("Failed to save memory settings") from exc
        return settings


def category_counts(records: Iterable[MemoryRecord]) -> dict[str, int]:
    counts = {category: 0 for category in CATEGORIES}
    for record in records:
        counts[record.category] = counts.get(record.category, 0) + 1
    return counts


def category_type(value: str) -> MemoryCategory:
    if value not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}")
    return value  # type: ignore[return-value]
