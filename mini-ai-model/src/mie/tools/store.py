"""SQLite persistence for tool permissions, approved directories, approvals and audit.

Every query is parameterised and owner-scoped. The audit table is append-only:
this store exposes no update or delete path for audit rows.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mie.core.exceptions import ToolStoreError
from mie.tools.schemas import (
    ApprovalAction,
    ApprovalRecord,
    ApprovalStatus,
    AuditRecord,
    DirectoryRecord,
    ToolStatus,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_permissions (
    owner_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    requires_approval INTEGER,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, tool)
);
CREATE TABLE IF NOT EXISTS tool_directories (
    directory_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (owner_id, path)
);
CREATE TABLE IF NOT EXISTS tool_approvals (
    approval_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    action TEXT NOT NULL,
    tool TEXT,
    arguments_digest TEXT NOT NULL,
    arguments_preview TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_tool_approvals_owner ON tool_approvals (owner_id, status);
CREATE TABLE IF NOT EXISTS tool_audit (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    call_id TEXT NOT NULL,
    status TEXT NOT NULL,
    arguments_digest TEXT NOT NULL,
    arguments_preview TEXT NOT NULL DEFAULT '',
    error_code TEXT,
    error_message TEXT,
    duration_ms REAL NOT NULL DEFAULT 0,
    output_bytes INTEGER NOT NULL DEFAULT 0,
    approval_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_tool_audit_owner ON tool_audit (owner_id, record_id);
"""


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


class SQLiteToolStore:
    """Thread-safe SQLite store for the tool framework."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ToolStoreError(f"Cannot create tool store directory: {exc}") from exc
        try:
            with self._connection() as conn:
                conn.executescript(_SCHEMA)
        except sqlite3.Error as exc:
            raise ToolStoreError(f"Cannot initialise tool store: {exc}") from exc

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        try:
            conn = sqlite3.connect(self.path, timeout=10.0, check_same_thread=False)
        except sqlite3.Error as exc:
            raise ToolStoreError(f"Cannot open tool store: {exc}") from exc
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise ToolStoreError(f"Tool store operation failed: {exc}") from exc
        finally:
            conn.close()

    def close(self) -> None:
        """Nothing persistent is held open; kept for a symmetric lifecycle API."""

    # ------------------------------------------------------------------ permissions
    def get_permission(self, owner_id: str, tool: str) -> dict[str, Any] | None:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT allowed, requires_approval FROM tool_permissions "
                "WHERE owner_id = ? AND tool = ?",
                (owner_id, tool),
            ).fetchone()
        if row is None:
            return None
        return {
            "allowed": bool(row["allowed"]),
            "requires_approval": _parse_bool(row["requires_approval"]),
        }

    def list_permissions(self, owner_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT tool, allowed, requires_approval FROM tool_permissions "
                "WHERE owner_id = ? ORDER BY tool",
                (owner_id,),
            ).fetchall()
        return [
            {
                "tool": row["tool"],
                "allowed": bool(row["allowed"]),
                "requires_approval": _parse_bool(row["requires_approval"]),
            }
            for row in rows
        ]

    def set_permission(
        self,
        owner_id: str,
        tool: str,
        allowed: bool,
        requires_approval: bool | None,
        updated_at: datetime,
    ) -> None:
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO tool_permissions "
                "(owner_id, tool, allowed, requires_approval, updated_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (owner_id, tool) DO UPDATE SET "
                "allowed = excluded.allowed, requires_approval = excluded.requires_approval, "
                "updated_at = excluded.updated_at",
                (
                    owner_id,
                    tool,
                    int(allowed),
                    None if requires_approval is None else int(requires_approval),
                    _iso(updated_at),
                ),
            )

    # ------------------------------------------------------------------ directories
    def add_directory(self, owner_id: str, path: str, created_at: datetime) -> DirectoryRecord:
        record = DirectoryRecord(
            directory_id=uuid.uuid4().hex,
            owner_id=owner_id,
            path=path,
            created_at=created_at,
        )
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO tool_directories (directory_id, owner_id, path, created_at) "
                "VALUES (?, ?, ?, ?)",
                (record.directory_id, owner_id, path, _iso(created_at)),
            )
        return record

    def directory_exists(self, owner_id: str, path: str) -> bool:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM tool_directories WHERE owner_id = ? AND path = ?",
                (owner_id, path),
            ).fetchone()
        return row is not None

    def list_directories(self, owner_id: str) -> list[DirectoryRecord]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT directory_id, owner_id, path, created_at FROM tool_directories "
                "WHERE owner_id = ? ORDER BY created_at, path",
                (owner_id,),
            ).fetchall()
        return [
            DirectoryRecord(
                directory_id=row["directory_id"],
                owner_id=row["owner_id"],
                path=row["path"],
                created_at=_parse_iso(row["created_at"]),
            )
            for row in rows
        ]

    def delete_directory(self, owner_id: str, directory_id: str) -> bool:
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM tool_directories WHERE owner_id = ? AND directory_id = ?",
                (owner_id, directory_id),
            )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------ approvals
    def create_approval(
        self,
        *,
        owner_id: str,
        action: ApprovalAction,
        tool: str | None,
        arguments_digest: str,
        arguments_preview: str,
        created_at: datetime,
        expires_at: datetime,
    ) -> ApprovalRecord:
        record = ApprovalRecord(
            approval_id=uuid.uuid4().hex,
            owner_id=owner_id,
            action=action,
            tool=tool,
            arguments_digest=arguments_digest,
            arguments_preview=arguments_preview,
            status=ApprovalStatus.PENDING,
            created_at=created_at,
            expires_at=expires_at,
        )
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO tool_approvals (approval_id, owner_id, action, tool, "
                "arguments_digest, arguments_preview, status, created_at, expires_at, decided_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    record.approval_id,
                    owner_id,
                    action.value,
                    tool,
                    arguments_digest,
                    arguments_preview,
                    record.status.value,
                    _iso(created_at),
                    _iso(expires_at),
                ),
            )
        return record

    def get_approval(self, owner_id: str, approval_id: str) -> ApprovalRecord | None:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT approval_id, owner_id, action, tool, arguments_digest, "
                "arguments_preview, status, created_at, expires_at, decided_at "
                "FROM tool_approvals WHERE owner_id = ? AND approval_id = ?",
                (owner_id, approval_id),
            ).fetchone()
        return self._row_to_approval(row) if row is not None else None

    def find_reusable_approval(
        self,
        *,
        owner_id: str,
        action: ApprovalAction,
        tool: str | None,
        arguments_digest: str,
        now: datetime,
    ) -> ApprovalRecord | None:
        """Return a still-pending approval for identical args, else None."""
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT approval_id, owner_id, action, tool, arguments_digest, "
                "arguments_preview, status, created_at, expires_at, decided_at "
                "FROM tool_approvals WHERE owner_id = ? AND action = ? AND tool IS ? "
                "AND arguments_digest = ? AND status = ? AND expires_at > ? "
                "ORDER BY created_at DESC LIMIT 1",
                (
                    owner_id,
                    action.value,
                    tool,
                    arguments_digest,
                    ApprovalStatus.PENDING.value,
                    _iso(now),
                ),
            ).fetchone()
        return self._row_to_approval(row) if row is not None else None

    def list_approvals(
        self, owner_id: str, *, status: ApprovalStatus | None = None, limit: int = 50
    ) -> list[ApprovalRecord]:
        query = (
            "SELECT approval_id, owner_id, action, tool, arguments_digest, arguments_preview, "
            "status, created_at, expires_at, decided_at FROM tool_approvals WHERE owner_id = ?"
        )
        params: list[Any] = [owner_id]
        if status is not None:
            query += " AND status = ?"
            params.append(status.value)
        query += " ORDER BY created_at DESC, approval_id LIMIT ?"
        params.append(limit)
        with self._lock, self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_approval(row) for row in rows]

    def decide_approval(
        self,
        *,
        owner_id: str,
        approval_id: str,
        approve: bool,
        now: datetime,
    ) -> ApprovalRecord | None:
        """Approve or deny a pending, unexpired approval. Returns None if not applicable."""
        new_status = ApprovalStatus.APPROVED if approve else ApprovalStatus.DENIED
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                "UPDATE tool_approvals SET status = ?, decided_at = ? "
                "WHERE owner_id = ? AND approval_id = ? AND status = ? AND expires_at > ?",
                (
                    new_status.value,
                    _iso(now),
                    owner_id,
                    approval_id,
                    ApprovalStatus.PENDING.value,
                    _iso(now),
                ),
            )
            if cursor.rowcount != 1:
                return None
            row = conn.execute(
                "SELECT approval_id, owner_id, action, tool, arguments_digest, "
                "arguments_preview, status, created_at, expires_at, decided_at "
                "FROM tool_approvals WHERE owner_id = ? AND approval_id = ?",
                (owner_id, approval_id),
            ).fetchone()
        return self._row_to_approval(row) if row is not None else None

    def consume_approval(
        self,
        *,
        owner_id: str,
        approval_id: str,
        action: ApprovalAction,
        tool: str | None,
        arguments_digest: str,
        now: datetime,
    ) -> bool:
        """Atomically spend an approved token bound to owner, action, tool and args."""
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                "UPDATE tool_approvals SET status = ?, decided_at = ? "
                "WHERE owner_id = ? AND approval_id = ? AND status = ? AND action = ? "
                "AND tool IS ? AND arguments_digest = ? AND expires_at > ?",
                (
                    ApprovalStatus.CONSUMED.value,
                    _iso(now),
                    owner_id,
                    approval_id,
                    ApprovalStatus.APPROVED.value,
                    action.value,
                    tool,
                    arguments_digest,
                    _iso(now),
                ),
            )
        return cursor.rowcount == 1

    def expire_stale_approvals(self, now: datetime) -> int:
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                "UPDATE tool_approvals SET status = ? WHERE status IN (?, ?) AND expires_at <= ?",
                (
                    ApprovalStatus.EXPIRED.value,
                    ApprovalStatus.PENDING.value,
                    ApprovalStatus.APPROVED.value,
                    _iso(now),
                ),
            )
        return cursor.rowcount

    @staticmethod
    def _row_to_approval(row: sqlite3.Row) -> ApprovalRecord:
        return ApprovalRecord(
            approval_id=row["approval_id"],
            owner_id=row["owner_id"],
            action=ApprovalAction(row["action"]),
            tool=row["tool"],
            arguments_digest=row["arguments_digest"],
            arguments_preview=row["arguments_preview"],
            status=ApprovalStatus(row["status"]),
            created_at=_parse_iso(row["created_at"]),
            expires_at=_parse_iso(row["expires_at"]),
            decided_at=_parse_iso(row["decided_at"]) if row["decided_at"] else None,
        )

    # ------------------------------------------------------------------ audit
    def insert_audit(
        self,
        *,
        timestamp: datetime,
        owner_id: str,
        tool: str,
        call_id: str,
        status: ToolStatus,
        arguments_digest: str,
        arguments_preview: str,
        error_code: str | None,
        error_message: str | None,
        duration_ms: float,
        output_bytes: int,
        approval_id: str | None,
    ) -> int:
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                "INSERT INTO tool_audit (timestamp, owner_id, tool, call_id, status, "
                "arguments_digest, arguments_preview, error_code, error_message, "
                "duration_ms, output_bytes, approval_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _iso(timestamp),
                    owner_id,
                    tool,
                    call_id,
                    status.value,
                    arguments_digest,
                    arguments_preview,
                    error_code,
                    error_message,
                    float(duration_ms),
                    int(output_bytes),
                    approval_id,
                ),
            )
            return int(cursor.lastrowid or 0)

    def list_audit(
        self,
        owner_id: str,
        *,
        tool: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[AuditRecord]:
        query = (
            "SELECT record_id, timestamp, owner_id, tool, call_id, status, arguments_digest, "
            "arguments_preview, error_code, error_message, duration_ms, output_bytes, approval_id "
            "FROM tool_audit WHERE owner_id = ?"
        )
        params: list[Any] = [owner_id]
        if tool is not None:
            query += " AND tool = ?"
            params.append(tool)
        query += " ORDER BY record_id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._lock, self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_audit(row) for row in rows]

    def get_audit(self, owner_id: str, record_id: int) -> AuditRecord | None:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT record_id, timestamp, owner_id, tool, call_id, status, arguments_digest, "
                "arguments_preview, error_code, error_message, duration_ms, output_bytes, "
                "approval_id FROM tool_audit WHERE owner_id = ? AND record_id = ?",
                (owner_id, record_id),
            ).fetchone()
        return self._row_to_audit(row) if row is not None else None

    @staticmethod
    def _row_to_audit(row: sqlite3.Row) -> AuditRecord:
        return AuditRecord(
            record_id=int(row["record_id"]),
            timestamp=_parse_iso(row["timestamp"]),
            owner_id=row["owner_id"],
            tool=row["tool"],
            call_id=row["call_id"],
            status=ToolStatus(row["status"]),
            arguments_digest=row["arguments_digest"],
            arguments_preview=row["arguments_preview"],
            error_code=row["error_code"],
            error_message=row["error_message"],
            duration_ms=max(0.0, float(row["duration_ms"])),
            output_bytes=max(0, int(row["output_bytes"])),
            approval_id=row["approval_id"],
        )
