"""Thread-safe SQLite persistence for the training laboratory.

Every query is parameterised and owner-scoped. Datasets, runs, checkpoints and
logs of another owner are invisible, exactly like missing rows.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mie.core.exceptions import TrainingStoreError
from mie.training.schemas import (
    CheckpointRecord,
    DatasetRecord,
    DatasetValidation,
    HardwareAssessment,
    LogRecord,
    RunStatus,
    TrainingConfig,
    TrainingMetrics,
    TrainingProgress,
    TrainingRun,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS training_datasets (
    dataset_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    name TEXT NOT NULL,
    filename TEXT NOT NULL,
    format TEXT NOT NULL,
    licence TEXT NOT NULL,
    source TEXT NOT NULL,
    rights_confirmed_at TEXT,
    description TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    record_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    validation_json TEXT NOT NULL,
    storage_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_training_datasets_owner
    ON training_datasets (owner_id, created_at);

CREATE TABLE IF NOT EXISTS training_runs (
    run_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_licence TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    base_model_id TEXT NOT NULL,
    base_model_name TEXT NOT NULL,
    base_model_licence TEXT NOT NULL,
    base_model_source TEXT NOT NULL,
    technique TEXT NOT NULL,
    status TEXT NOT NULL,
    config_json TEXT NOT NULL,
    hardware_json TEXT NOT NULL,
    progress_json TEXT NOT NULL,
    metrics_json TEXT,
    error TEXT,
    adapter_path TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_training_runs_owner
    ON training_runs (owner_id, created_at);

CREATE TABLE IF NOT EXISTS training_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    filename TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    train_loss REAL NOT NULL,
    val_loss REAL NOT NULL,
    val_perplexity REAL NOT NULL,
    val_accuracy REAL NOT NULL,
    is_best INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (run_id, step)
);
CREATE INDEX IF NOT EXISTS idx_training_checkpoints_owner
    ON training_checkpoints (owner_id, run_id, checkpoint_id);

CREATE TABLE IF NOT EXISTS training_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    step INTEGER NOT NULL DEFAULT 0,
    epoch INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_training_logs_owner
    ON training_logs (owner_id, run_id, log_id);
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


def _json(value: Any) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class SQLiteTrainingStore:
    """SQLite store for datasets, training runs, checkpoints and logs."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise TrainingStoreError(f"Cannot create training store directory: {exc}") from exc
        try:
            with self._connection() as conn:
                conn.executescript(_SCHEMA)
                # Older lab databases have no permissions record. Preserve that
                # distinction even when the licence field was populated.
                conn.execute("BEGIN IMMEDIATE")
                columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(training_datasets)")
                }
                if "rights_confirmed_at" not in columns:
                    conn.execute(
                        "ALTER TABLE training_datasets ADD COLUMN rights_confirmed_at TEXT"
                    )
        except sqlite3.Error as exc:
            raise TrainingStoreError(f"Cannot initialise training store: {exc}") from exc

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        try:
            conn = sqlite3.connect(self.path, timeout=10.0, check_same_thread=False)
        except sqlite3.Error as exc:
            raise TrainingStoreError(f"Cannot open training store: {exc}") from exc
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise TrainingStoreError(f"Training store operation failed: {exc}") from exc
        finally:
            conn.close()

    # ------------------------------------------------------------------ datasets

    def create_dataset(self, record: DatasetRecord, storage_path: str) -> None:
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO training_datasets (
                    dataset_id, owner_id, name, filename, format, licence, source,
                    description, size_bytes, content_sha256, record_count, status,
                    validation_json, storage_path, created_at, updated_at, rights_confirmed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.dataset_id,
                    record.owner_id,
                    record.name,
                    record.filename,
                    record.format,
                    record.licence,
                    record.source,
                    record.description,
                    record.size_bytes,
                    record.content_sha256,
                    record.record_count,
                    record.status.value,
                    _json(record.validation),
                    storage_path,
                    _iso(record.created_at),
                    _iso(record.updated_at),
                    _iso(record.rights_confirmed_at) if record.rights_confirmed_at else None,
                ),
            )

    def set_dataset_rights(self, record: DatasetRecord, confirmed: bool, now: datetime) -> None:
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE training_datasets
                   SET rights_confirmed_at = CASE WHEN ? THEN COALESCE(rights_confirmed_at, ?) END,
                       updated_at = ?
                 WHERE dataset_id = ? AND owner_id = ? AND content_sha256 = ?
                """,
                (
                    confirmed,
                    _iso(now),
                    _iso(now),
                    record.dataset_id,
                    record.owner_id,
                    record.content_sha256,
                ),
            )
            if cursor.rowcount != 1:
                raise TrainingStoreError("Dataset changed during confirmation")

    def update_dataset(self, record: DatasetRecord) -> None:
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE training_datasets
                   SET record_count = ?, status = ?, validation_json = ?, updated_at = ?
                 WHERE dataset_id = ? AND owner_id = ?
                """,
                (
                    record.record_count,
                    record.status.value,
                    _json(record.validation),
                    _iso(record.updated_at),
                    record.dataset_id,
                    record.owner_id,
                ),
            )
            if cursor.rowcount == 0:
                raise TrainingStoreError("Dataset disappeared during update")

    def _dataset_from_row(self, row: sqlite3.Row) -> DatasetRecord:
        try:
            validation = DatasetValidation.model_validate_json(row["validation_json"])
            return DatasetRecord(
                dataset_id=row["dataset_id"],
                owner_id=row["owner_id"],
                name=row["name"],
                filename=row["filename"],
                format=row["format"],
                licence=row["licence"],
                source=row["source"],
                rights_confirmed_at=(
                    _parse_iso(row["rights_confirmed_at"]) if row["rights_confirmed_at"] else None
                ),
                description=row["description"],
                size_bytes=row["size_bytes"],
                content_sha256=row["content_sha256"],
                record_count=row["record_count"],
                status=row["status"],
                validation=validation,
                created_at=_parse_iso(row["created_at"]),
                updated_at=_parse_iso(row["updated_at"]),
            )
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise TrainingStoreError("Stored dataset metadata is corrupt") from exc

    def get_dataset(self, owner_id: str, dataset_id: str) -> DatasetRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM training_datasets WHERE owner_id = ? AND dataset_id = ?",
                (owner_id, dataset_id),
            ).fetchone()
        return self._dataset_from_row(row) if row else None

    def get_dataset_storage_path(self, owner_id: str, dataset_id: str) -> str | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT storage_path FROM training_datasets WHERE owner_id = ? AND dataset_id = ?",
                (owner_id, dataset_id),
            ).fetchone()
        return str(row["storage_path"]) if row else None

    def list_datasets(self, owner_id: str) -> list[DatasetRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM training_datasets WHERE owner_id = ? ORDER BY created_at DESC",
                (owner_id,),
            ).fetchall()
        return [self._dataset_from_row(row) for row in rows]

    # ---------------------------------------------------------------------- runs

    def create_run(self, run: TrainingRun) -> None:
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO training_runs (
                    run_id, owner_id, name, dataset_id, dataset_name, dataset_licence,
                    dataset_source, dataset_sha256, base_model_id, base_model_name,
                    base_model_licence, base_model_source, technique, status,
                    config_json, hardware_json, progress_json, metrics_json, error,
                    adapter_path, created_at, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.owner_id,
                    run.name,
                    run.dataset_id,
                    run.dataset_name,
                    run.dataset_licence,
                    run.dataset_source,
                    run.dataset_sha256,
                    run.base_model_id,
                    run.base_model_name,
                    run.base_model_licence,
                    run.base_model_source,
                    run.technique,
                    run.status.value,
                    _json(run.config),
                    _json(run.hardware),
                    _json(run.progress),
                    _json(run.metrics) if run.metrics is not None else None,
                    run.error,
                    run.adapter_path,
                    _iso(run.created_at),
                    _iso(run.started_at) if run.started_at else None,
                    _iso(run.finished_at) if run.finished_at else None,
                ),
            )

    def update_run(self, run: TrainingRun) -> None:
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE training_runs
                   SET status = ?, hardware_json = ?, progress_json = ?,
                       metrics_json = ?, error = ?, adapter_path = ?,
                       started_at = ?, finished_at = ?
                 WHERE run_id = ? AND owner_id = ?
                """,
                (
                    run.status.value,
                    _json(run.hardware),
                    _json(run.progress),
                    _json(run.metrics) if run.metrics is not None else None,
                    run.error,
                    run.adapter_path,
                    _iso(run.started_at) if run.started_at else None,
                    _iso(run.finished_at) if run.finished_at else None,
                    run.run_id,
                    run.owner_id,
                ),
            )
            if cursor.rowcount == 0:
                raise TrainingStoreError("Training run disappeared during update")

    def _run_from_row(self, row: sqlite3.Row) -> TrainingRun:
        try:
            metrics = (
                TrainingMetrics.model_validate_json(row["metrics_json"])
                if row["metrics_json"]
                else None
            )
            return TrainingRun(
                run_id=row["run_id"],
                owner_id=row["owner_id"],
                name=row["name"],
                dataset_id=row["dataset_id"],
                dataset_name=row["dataset_name"],
                dataset_licence=row["dataset_licence"],
                dataset_source=row["dataset_source"],
                dataset_sha256=row["dataset_sha256"],
                base_model_id=row["base_model_id"],
                base_model_name=row["base_model_name"],
                base_model_licence=row["base_model_licence"],
                base_model_source=row["base_model_source"],
                technique=row["technique"],
                status=RunStatus(row["status"]),
                config=TrainingConfig.model_validate_json(row["config_json"]),
                hardware=HardwareAssessment.model_validate_json(row["hardware_json"]),
                progress=TrainingProgress.model_validate_json(row["progress_json"]),
                metrics=metrics,
                error=row["error"],
                adapter_path=row["adapter_path"],
                created_at=_parse_iso(row["created_at"]),
                started_at=_parse_iso(row["started_at"]) if row["started_at"] else None,
                finished_at=_parse_iso(row["finished_at"]) if row["finished_at"] else None,
            )
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise TrainingStoreError("Stored training run metadata is corrupt") from exc

    def get_run(self, owner_id: str, run_id: str) -> TrainingRun | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM training_runs WHERE owner_id = ? AND run_id = ?",
                (owner_id, run_id),
            ).fetchone()
        return self._run_from_row(row) if row else None

    def list_runs(self, owner_id: str, dataset_id: str | None = None) -> list[TrainingRun]:
        with self._connection() as conn:
            if dataset_id is None:
                rows = conn.execute(
                    "SELECT * FROM training_runs WHERE owner_id = ? ORDER BY created_at DESC",
                    (owner_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM training_runs
                     WHERE owner_id = ? AND dataset_id = ?
                     ORDER BY created_at DESC
                    """,
                    (owner_id, dataset_id),
                ).fetchall()
        return [self._run_from_row(row) for row in rows]

    # --------------------------------------------------------------- checkpoints

    def _checkpoint_from_row(self, row: sqlite3.Row) -> CheckpointRecord:
        return CheckpointRecord(
            checkpoint_id=row["checkpoint_id"],
            run_id=row["run_id"],
            step=row["step"],
            epoch=row["epoch"],
            filename=row["filename"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            train_loss=row["train_loss"],
            val_loss=row["val_loss"],
            val_perplexity=row["val_perplexity"],
            val_accuracy=row["val_accuracy"],
            is_best=bool(row["is_best"]),
            created_at=_parse_iso(row["created_at"]),
        )

    def add_checkpoint(
        self,
        *,
        owner_id: str,
        run_id: str,
        step: int,
        epoch: int,
        filename: str,
        size_bytes: int,
        sha256: str,
        train_loss: float,
        val_loss: float,
        val_perplexity: float,
        val_accuracy: float,
        is_best: bool,
        created_at: datetime,
    ) -> CheckpointRecord:
        with self._lock, self._connection() as conn:
            if is_best:
                conn.execute(
                    """
                    UPDATE training_checkpoints SET is_best = 0
                     WHERE owner_id = ? AND run_id = ? AND is_best = 1
                    """,
                    (owner_id, run_id),
                )
            cursor = conn.execute(
                """
                INSERT INTO training_checkpoints (
                    run_id, owner_id, step, epoch, filename, size_bytes, sha256,
                    train_loss, val_loss, val_perplexity, val_accuracy, is_best, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id, step) DO UPDATE SET
                    epoch = excluded.epoch,
                    filename = excluded.filename,
                    size_bytes = excluded.size_bytes,
                    sha256 = excluded.sha256,
                    train_loss = excluded.train_loss,
                    val_loss = excluded.val_loss,
                    val_perplexity = excluded.val_perplexity,
                    val_accuracy = excluded.val_accuracy,
                    is_best = excluded.is_best,
                    created_at = excluded.created_at
                """,
                (
                    run_id,
                    owner_id,
                    step,
                    epoch,
                    filename,
                    size_bytes,
                    sha256,
                    train_loss,
                    val_loss,
                    val_perplexity,
                    val_accuracy,
                    1 if is_best else 0,
                    _iso(created_at),
                ),
            )
            checkpoint_id = cursor.lastrowid
            row = conn.execute(
                """
                SELECT * FROM training_checkpoints
                 WHERE owner_id = ? AND run_id = ? AND step = ?
                """,
                (owner_id, run_id, step),
            ).fetchone()
        if row is None:
            raise TrainingStoreError("Checkpoint disappeared after insert")
        record = self._checkpoint_from_row(row)
        return record.model_copy(update={"checkpoint_id": checkpoint_id or record.checkpoint_id})

    def list_checkpoints(self, owner_id: str, run_id: str) -> list[CheckpointRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM training_checkpoints
                 WHERE owner_id = ? AND run_id = ?
                 ORDER BY step ASC
                """,
                (owner_id, run_id),
            ).fetchall()
        return [self._checkpoint_from_row(row) for row in rows]

    def get_checkpoint(
        self, owner_id: str, run_id: str, step: int | None = None
    ) -> CheckpointRecord | None:
        with self._connection() as conn:
            if step is None:
                row = conn.execute(
                    """
                    SELECT * FROM training_checkpoints
                     WHERE owner_id = ? AND run_id = ?
                     ORDER BY is_best DESC, step DESC
                     LIMIT 1
                    """,
                    (owner_id, run_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM training_checkpoints
                     WHERE owner_id = ? AND run_id = ? AND step = ?
                    """,
                    (owner_id, run_id, step),
                ).fetchone()
        return self._checkpoint_from_row(row) if row else None

    # ---------------------------------------------------------------------- logs

    def add_log(
        self,
        *,
        owner_id: str,
        run_id: str,
        level: str,
        message: str,
        step: int = 0,
        epoch: int = 0,
        created_at: datetime | None = None,
    ) -> None:
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO training_logs "
                "(run_id, owner_id, level, message, step, epoch, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    owner_id,
                    level.upper(),
                    message,
                    step,
                    epoch,
                    _iso(created_at or datetime.now(UTC)),
                ),
            )

    def list_logs(
        self,
        owner_id: str,
        run_id: str,
        *,
        limit: int = 500,
        offset: int = 0,
    ) -> tuple[list[LogRecord], int]:
        with self._connection() as conn:
            total_row = conn.execute(
                "SELECT COUNT(*) AS total FROM training_logs WHERE owner_id = ? AND run_id = ?",
                (owner_id, run_id),
            ).fetchone()
            rows = conn.execute(
                """
                SELECT * FROM training_logs
                 WHERE owner_id = ? AND run_id = ?
                 ORDER BY log_id ASC
                 LIMIT ? OFFSET ?
                """,
                (owner_id, run_id, limit, offset),
            ).fetchall()
        total = int(total_row["total"]) if total_row else 0
        items = [
            LogRecord(
                log_id=row["log_id"],
                run_id=row["run_id"],
                level=row["level"],
                message=row["message"],
                step=row["step"],
                epoch=row["epoch"],
                created_at=_parse_iso(row["created_at"]),
            )
            for row in rows
        ]
        return items, total
