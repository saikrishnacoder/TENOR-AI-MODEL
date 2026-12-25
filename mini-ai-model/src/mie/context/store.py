"""Conversation persistence.

``SQLiteSessionStore`` is the default (and only shipped) store: one SQLite file
holding sessions and their messages, with the owner id on the session row and
every query filtered by it. A session id is unguessable and useless without its
owner, so a caller who supplies another owner's id gets "not found" rather than
someone else's history.

The store is a small interface (``SessionStore``) so a different backend can be
supplied without touching the managers.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from mie.context.schemas import Message, Session, utc_now
from mie.core.exceptions import ContextStoreError

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    title TEXT,
    system_instructions TEXT,
    strategy TEXT NOT NULL DEFAULT 'summarise',
    max_context_tokens INTEGER,
    reserved_output_tokens INTEGER,
    summary TEXT,
    summary_upto_id INTEGER NOT NULL DEFAULT 0,
    message_count INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_owner ON sessions(owner_id, updated_at);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant')),
    content TEXT NOT NULL,
    tokens INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""

_SESSION_COLUMNS = (
    "session_id",
    "owner_id",
    "title",
    "system_instructions",
    "strategy",
    "max_context_tokens",
    "reserved_output_tokens",
    "summary",
    "summary_upto_id",
    "message_count",
    "metadata_json",
    "created_at",
    "updated_at",
)


def _dump_metadata(value: Mapping[str, Any] | None) -> str:
    return json.dumps(dict(value or {}), ensure_ascii=False, sort_keys=True)


def _load_metadata(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _to_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _from_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


class SessionStore(Protocol):
    """Storage interface used by ``SessionManager`` and ``ConversationManager``."""

    def initialize(self) -> None: ...

    def create_session(self, session: Session) -> Session: ...

    def get_session(self, session_id: str, owner_id: str) -> Session | None: ...

    def list_sessions(
        self, owner_id: str, *, limit: int = 50, offset: int = 0
    ) -> list[Session]: ...

    def update_session(self, session_id: str, owner_id: str, **fields: Any) -> Session | None: ...

    def delete_session(self, session_id: str, owner_id: str) -> bool: ...

    def reset_session(self, session_id: str, owner_id: str, **fields: Any) -> Session | None: ...

    def add_message(self, message: Message, *, owner_id: str) -> Message: ...

    def add_messages(self, messages: list[Message], *, owner_id: str) -> list[Message]: ...

    def list_messages(
        self, session_id: str, owner_id: str, *, after_id: int = 0, limit: int | None = None
    ) -> list[Message]: ...


class SQLiteSessionStore:
    """Sessions and messages in a single SQLite database file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._initialised = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # SQLite's transaction context alone leaves the file handle open.
        with closing(sqlite3.connect(self.path, timeout=10.0, isolation_level=None)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn

    def initialize(self) -> None:
        with self._lock:
            if self._initialised:
                return
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self._connect() as conn:
                    conn.execute("PRAGMA journal_mode = WAL")
                    conn.executescript(_SCHEMA)
                    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            except (OSError, sqlite3.Error) as exc:
                raise ContextStoreError(
                    "could not initialise the conversation database", path=str(self.path)
                ) from exc
            self._initialised = True

    # ------------------------------------------------------------------ rows
    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> Session:
        return Session(
            session_id=row["session_id"],
            owner_id=row["owner_id"],
            title=row["title"],
            system_instructions=row["system_instructions"],
            strategy=row["strategy"],
            max_context_tokens=row["max_context_tokens"],
            reserved_output_tokens=row["reserved_output_tokens"],
            summary=row["summary"],
            summary_upto_id=row["summary_upto_id"],
            message_count=row["message_count"],
            metadata=_load_metadata(row["metadata_json"]),
            created_at=_from_iso(row["created_at"]),
            updated_at=_from_iso(row["updated_at"]),
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Message:
        return Message(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            tokens=row["tokens"],
            metadata=_load_metadata(row["metadata_json"]),
            created_at=_from_iso(row["created_at"]),
        )

    # -------------------------------------------------------------- sessions
    def create_session(self, session: Session) -> Session:
        self.initialize()
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT INTO sessions ("
                    + ", ".join(_SESSION_COLUMNS)
                    + ") VALUES ("
                    + ", ".join("?" for _ in _SESSION_COLUMNS)
                    + ")",
                    (
                        session.session_id,
                        session.owner_id,
                        session.title,
                        session.system_instructions,
                        session.strategy,
                        session.max_context_tokens,
                        session.reserved_output_tokens,
                        session.summary,
                        session.summary_upto_id,
                        session.message_count,
                        _dump_metadata(session.metadata),
                        _to_iso(session.created_at),
                        _to_iso(session.updated_at),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ContextStoreError("session id already exists") from exc
        except sqlite3.Error as exc:
            raise ContextStoreError("could not create the session") from exc
        return session

    def get_session(self, session_id: str, owner_id: str) -> Session | None:
        self.initialize()
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ? AND owner_id = ?",
                    (session_id, owner_id),
                ).fetchone()
        except sqlite3.Error as exc:
            raise ContextStoreError("could not read the session") from exc
        return self._row_to_session(row) if row is not None else None

    def list_sessions(self, owner_id: str, *, limit: int = 50, offset: int = 0) -> list[Session]:
        self.initialize()
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE owner_id = ? "
                    "ORDER BY updated_at DESC, session_id ASC LIMIT ? OFFSET ?",
                    (owner_id, max(1, limit), max(0, offset)),
                ).fetchall()
        except sqlite3.Error as exc:
            raise ContextStoreError("could not list sessions") from exc
        return [self._row_to_session(row) for row in rows]

    def _update(
        self, conn: sqlite3.Connection, session_id: str, owner_id: str, fields: Mapping[str, Any]
    ) -> bool:
        allowed = {
            "title",
            "system_instructions",
            "strategy",
            "max_context_tokens",
            "reserved_output_tokens",
            "summary",
            "summary_upto_id",
            "message_count",
            "metadata",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"cannot update fields: {sorted(unknown)}")
        assignments: list[str] = []
        values: list[Any] = []
        for key, value in fields.items():
            if key == "metadata":
                assignments.append("metadata_json = ?")
                values.append(_dump_metadata(value))
            else:
                assignments.append(f"{key} = ?")
                values.append(value)
        assignments.append("updated_at = ?")
        values.append(_to_iso(utc_now()))
        values.extend([session_id, owner_id])
        cursor = conn.execute(
            f"UPDATE sessions SET {', '.join(assignments)} WHERE session_id = ? AND owner_id = ?",
            values,
        )
        return cursor.rowcount > 0

    def update_session(self, session_id: str, owner_id: str, **fields: Any) -> Session | None:
        self.initialize()
        try:
            with self._lock, self._connect() as conn:
                if not self._update(conn, session_id, owner_id, fields):
                    return None
        except sqlite3.Error as exc:
            raise ContextStoreError("could not update the session") from exc
        return self.get_session(session_id, owner_id)

    def delete_session(self, session_id: str, owner_id: str) -> bool:
        self.initialize()
        try:
            with self._lock, self._connect() as conn:
                cursor = conn.execute(
                    "DELETE FROM sessions WHERE session_id = ? AND owner_id = ?",
                    (session_id, owner_id),
                )
                return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise ContextStoreError("could not delete the session") from exc

    def reset_session(self, session_id: str, owner_id: str, **fields: Any) -> Session | None:
        """Delete every message of the session and apply ``fields`` atomically."""
        self.initialize()
        try:
            with self._lock, self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT session_id FROM sessions WHERE session_id = ? AND owner_id = ?",
                        (session_id, owner_id),
                    ).fetchone()
                    if row is None:
                        conn.execute("ROLLBACK")
                        return None
                    conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                    self._update(conn, session_id, owner_id, {"message_count": 0, **fields})
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except sqlite3.Error as exc:
            raise ContextStoreError("could not reset the session") from exc
        return self.get_session(session_id, owner_id)

    # -------------------------------------------------------------- messages
    def add_message(self, message: Message, *, owner_id: str) -> Message:
        return self.add_messages([message], owner_id=owner_id)[0]

    def add_messages(self, messages: list[Message], *, owner_id: str) -> list[Message]:
        if not messages:
            return []
        session_ids = {message.session_id for message in messages}
        if len(session_ids) != 1 or None in session_ids:
            raise ValueError("messages must belong to one session")
        session_id = messages[0].session_id
        self.initialize()
        try:
            with self._lock, self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT session_id FROM sessions WHERE session_id = ? AND owner_id = ?",
                        (session_id, owner_id),
                    ).fetchone()
                    if row is None:
                        raise ContextStoreError(
                            "the session does not exist for this owner",
                            session_id=session_id,
                        )
                    saved = []
                    for message in messages:
                        cursor = conn.execute(
                            "INSERT INTO messages (session_id, role, content, "
                            "tokens, metadata_json, "
                            "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                session_id,
                                message.role,
                                message.content,
                                message.tokens,
                                _dump_metadata(message.metadata),
                                _to_iso(message.created_at),
                            ),
                        )
                        saved.append(
                            message.model_copy(
                                update={"id": int(cursor.lastrowid or 0), "session_id": session_id}
                            )
                        )
                    conn.execute(
                        "UPDATE sessions SET message_count = message_count + ?, updated_at = ? "
                        "WHERE session_id = ?",
                        (len(messages), _to_iso(utc_now()), session_id),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except sqlite3.Error as exc:
            raise ContextStoreError("could not store the message") from exc
        return saved

    def list_messages(
        self, session_id: str, owner_id: str, *, after_id: int = 0, limit: int | None = None
    ) -> list[Message]:
        self.initialize()
        sql = (
            "SELECT m.* FROM messages m JOIN sessions s ON s.session_id = m.session_id "
            "WHERE m.session_id = ? AND s.owner_id = ? AND m.id > ? ORDER BY m.id ASC"
        )
        params: list[Any] = [session_id, owner_id, max(0, after_id)]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(0, limit))
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise ContextStoreError("could not read messages") from exc
        return [self._row_to_message(row) for row in rows]
