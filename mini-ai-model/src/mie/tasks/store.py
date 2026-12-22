"""SQLite persistence for planned tasks.

Every read is scoped by ``owner_id`` so one owner can never observe another
owner's goal or plan. Writes are small single-row transitions guarded by a lock.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

from mie.core.exceptions import TaskStoreError
from mie.tasks.schemas import PlanStep, TaskErrorDetail, TaskRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    model_id TEXT,
    max_steps INTEGER NOT NULL,
    plan_json TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_owner_created ON tasks(owner_id, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
"""

_COLUMNS = (
    "task_id, owner_id, goal, status, model_id, max_steps, plan_json, "
    "error_code, error_message, created_at, updated_at, started_at, finished_at"
)


class SQLiteTaskStore:
    """SQLite-backed task store (``<data_dir>/tasks.db`` by default)."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.database_path, timeout=10.0)
            connection.row_factory = sqlite3.Row
            return connection
        except (OSError, sqlite3.Error) as exc:
            raise TaskStoreError(f"Task store unavailable: {exc}") from exc

    def initialize(self) -> None:
        with self._lock, closing(self._connect()) as connection:
            try:
                connection.executescript(_SCHEMA)
                connection.commit()
            except sqlite3.Error as exc:
                raise TaskStoreError(f"Task store could not be initialised: {exc}") from exc

    def create(self, record: TaskRecord) -> None:
        with self._lock, closing(self._connect()) as connection:
            try:
                connection.execute(
                    f"INSERT INTO tasks ({_COLUMNS}) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        record.task_id,
                        record.owner_id,
                        record.goal,
                        record.status,
                        record.model_id,
                        record.max_steps,
                        None,
                        None,
                        None,
                        record.created_at,
                        record.updated_at,
                        record.started_at,
                        record.finished_at,
                    ),
                )
                connection.commit()
            except sqlite3.Error as exc:
                raise TaskStoreError(f"Task could not be stored: {exc}") from exc

    def get(self, owner_id: str, task_id: str) -> TaskRecord | None:
        with self._lock, closing(self._connect()) as connection:
            try:
                row = connection.execute(
                    f"SELECT {_COLUMNS} FROM tasks WHERE task_id = ? AND owner_id = ?",
                    (task_id, owner_id),
                ).fetchone()
            except sqlite3.Error as exc:
                raise TaskStoreError(f"Task could not be read: {exc}") from exc
        return _row_to_record(row) if row is not None else None

    def mark_running(self, task_id: str, *, updated_at: str) -> None:
        with self._lock, closing(self._connect()) as connection:
            try:
                connection.execute(
                    "UPDATE tasks SET status = 'running', started_at = ?, updated_at = ? "
                    "WHERE task_id = ?",
                    (updated_at, updated_at, task_id),
                )
                connection.commit()
            except sqlite3.Error as exc:
                raise TaskStoreError(f"Task could not be updated: {exc}") from exc

    def mark_succeeded(
        self, task_id: str, *, plan: list[PlanStep], model_id: str, updated_at: str
    ) -> None:
        plan_json = json.dumps([step.model_dump() for step in plan], ensure_ascii=False)
        with self._lock, closing(self._connect()) as connection:
            try:
                connection.execute(
                    "UPDATE tasks SET status = 'succeeded', plan_json = ?, model_id = ?, "
                    "error_code = NULL, error_message = NULL, finished_at = ?, updated_at = ? "
                    "WHERE task_id = ?",
                    (plan_json, model_id, updated_at, updated_at, task_id),
                )
                connection.commit()
            except sqlite3.Error as exc:
                raise TaskStoreError(f"Task could not be updated: {exc}") from exc

    def mark_failed(self, task_id: str, *, error: TaskErrorDetail, updated_at: str) -> None:
        with self._lock, closing(self._connect()) as connection:
            try:
                connection.execute(
                    "UPDATE tasks SET status = 'failed', error_code = ?, error_message = ?, "
                    "finished_at = ?, updated_at = ? WHERE task_id = ?",
                    (error.code, error.message, updated_at, updated_at, task_id),
                )
                connection.commit()
            except sqlite3.Error as exc:
                raise TaskStoreError(f"Task could not be updated: {exc}") from exc

    def recover_interrupted(self, *, updated_at: str) -> int:
        """Fail tasks left queued or running by a previous process."""
        with self._lock, closing(self._connect()) as connection:
            try:
                cursor = connection.execute(
                    "UPDATE tasks SET status = 'failed', error_code = 'task_interrupted', "
                    "error_message = 'The service restarted before this task finished.', "
                    "finished_at = ?, updated_at = ? WHERE status IN ('queued', 'running')",
                    (updated_at, updated_at),
                )
                connection.commit()
                return int(cursor.rowcount or 0)
            except sqlite3.Error as exc:
                raise TaskStoreError(f"Task store recovery failed: {exc}") from exc


def _row_to_record(row: sqlite3.Row) -> TaskRecord:
    plan = None
    if row["plan_json"]:
        plan = [PlanStep(**item) for item in json.loads(row["plan_json"])]
    error = None
    if row["error_code"]:
        error = TaskErrorDetail(code=row["error_code"], message=row["error_message"] or "")
    return TaskRecord(
        task_id=row["task_id"],
        owner_id=row["owner_id"],
        goal=row["goal"],
        status=row["status"],
        model_id=row["model_id"],
        max_steps=row["max_steps"],
        plan=plan,
        error=error,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )
