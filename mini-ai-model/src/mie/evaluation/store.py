"""Thread-safe SQLite persistence for evaluation runs, datasets and human scores.

Every owner-scoped query joins runs/datasets on ``owner_id`` so another owner's
ids behave exactly like missing rows. Item results and human evaluations live in
separate tables; a human score can never overwrite an automated one.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mie.core.exceptions import EvaluationStoreError
from mie.evaluation.schemas import (
    EvaluationDataset,
    EvaluationRun,
    HumanEvaluation,
    ItemResult,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_datasets (
    owner_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, dataset_id)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    status TEXT NOT NULL,
    model_id TEXT,
    requested_model_id TEXT,
    datasets_json TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    notes TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    error TEXT,
    item_count INTEGER NOT NULL DEFAULT 0,
    completed_items INTEGER NOT NULL DEFAULT 0,
    failed_items INTEGER NOT NULL DEFAULT 0,
    summary_json TEXT,
    environment_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_owner_created ON eval_runs(owner_id, created_at);

CREATE TABLE IF NOT EXISTS eval_items (
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    category TEXT NOT NULL,
    position INTEGER NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id),
    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_eval_items_run_pos ON eval_items(run_id, position);

CREATE TABLE IF NOT EXISTS eval_human (
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    score REAL,
    rubric_json TEXT NOT NULL,
    notes TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id, reviewer),
    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id) ON DELETE CASCADE
);
"""


class SQLiteEvaluationStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except sqlite3.Error as exc:
            raise EvaluationStoreError(f"Could not initialise evaluation store: {exc}") from exc

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise EvaluationStoreError(f"Evaluation store error: {exc}") from exc
        finally:
            conn.close()

    # ------------------------------------------------------------------ datasets
    def save_dataset(self, owner_id: str, dataset: EvaluationDataset) -> None:
        payload = dataset.model_dump(mode="json")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_datasets
                    (owner_id, dataset_id, name, version, sha256, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner_id, dataset_id) DO UPDATE SET
                    name=excluded.name, version=excluded.version, sha256=excluded.sha256,
                    payload_json=excluded.payload_json, created_at=excluded.created_at
                """,
                (
                    owner_id,
                    dataset.dataset_id,
                    dataset.name,
                    dataset.version,
                    dataset.sha256 or "",
                    json.dumps(payload),
                    dataset.created_at,
                ),
            )

    def get_custom_dataset(self, owner_id: str, dataset_id: str) -> EvaluationDataset | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM eval_datasets WHERE owner_id=? AND dataset_id=?",
                (owner_id, dataset_id),
            ).fetchone()
        if row is None:
            return None
        return self._dataset_from_row(row)

    def list_custom_datasets(self, owner_id: str) -> list[EvaluationDataset]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM eval_datasets WHERE owner_id=? ORDER BY dataset_id",
                (owner_id,),
            ).fetchall()
        return [self._dataset_from_row(row) for row in rows]

    @staticmethod
    def _dataset_from_row(row: sqlite3.Row) -> EvaluationDataset:
        dataset = EvaluationDataset.model_validate(json.loads(row["payload_json"]))
        dataset.builtin = False
        return dataset

    # ---------------------------------------------------------------------- runs
    def save_run(self, run: EvaluationRun) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs
                    (run_id, owner_id, status, model_id, requested_model_id, datasets_json,
                     settings_json, notes, created_at, started_at, completed_at, error,
                     item_count, completed_items, failed_items, summary_json, environment_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status, model_id=excluded.model_id,
                    requested_model_id=excluded.requested_model_id,
                    datasets_json=excluded.datasets_json, settings_json=excluded.settings_json,
                    notes=excluded.notes, started_at=excluded.started_at,
                    completed_at=excluded.completed_at, error=excluded.error,
                    item_count=excluded.item_count, completed_items=excluded.completed_items,
                    failed_items=excluded.failed_items, summary_json=excluded.summary_json,
                    environment_json=excluded.environment_json
                """,
                (
                    run.run_id,
                    run.owner_id,
                    run.status,
                    run.model_id,
                    run.requested_model_id,
                    json.dumps([ref.model_dump(mode="json") for ref in run.datasets]),
                    json.dumps(run.settings.model_dump(mode="json")),
                    run.notes,
                    run.created_at,
                    run.started_at,
                    run.completed_at,
                    run.error,
                    run.item_count,
                    run.completed_items,
                    run.failed_items,
                    json.dumps(run.summary.model_dump(mode="json")) if run.summary else None,
                    json.dumps(run.environment),
                ),
            )

    def get_run(self, owner_id: str, run_id: str) -> EvaluationRun | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_runs WHERE run_id=? AND owner_id=?",
                (run_id, owner_id),
            ).fetchone()
        if row is None:
            return None
        return self._run_from_row(row)

    def list_runs(self, owner_id: str, limit: int = 100) -> list[EvaluationRun]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs WHERE owner_id=? ORDER BY created_at DESC, rowid DESC "
                "LIMIT ?",
                (owner_id, limit),
            ).fetchall()
        return [self._run_from_row(row) for row in rows]

    def count_runs(self, owner_id: str) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total FROM eval_runs WHERE owner_id=?", (owner_id,)
            ).fetchone()
        return int(row["total"]) if row else 0

    @staticmethod
    def _run_from_row(row: sqlite3.Row) -> EvaluationRun:
        from mie.evaluation.schemas import DatasetRef, EvaluationRunSettings, RunSummary

        summary = json.loads(row["summary_json"]) if row["summary_json"] else None
        return EvaluationRun(
            run_id=row["run_id"],
            owner_id=row["owner_id"],
            status=row["status"],
            model_id=row["model_id"],
            requested_model_id=row["requested_model_id"],
            datasets=[
                DatasetRef.model_validate(value) for value in json.loads(row["datasets_json"])
            ],
            settings=EvaluationRunSettings.model_validate(json.loads(row["settings_json"])),
            notes=row["notes"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            error=row["error"],
            item_count=row["item_count"],
            completed_items=row["completed_items"],
            failed_items=row["failed_items"],
            summary=RunSummary.model_validate(summary) if summary else None,
            environment=json.loads(row["environment_json"] or "{}"),
        )

    # --------------------------------------------------------------------- items
    def save_item(self, result: ItemResult, position: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_items (run_id, item_id, category, position, result_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, item_id) DO UPDATE SET
                    category=excluded.category, position=excluded.position,
                    result_json=excluded.result_json
                """,
                (
                    result.run_id,
                    result.item_id,
                    result.category,
                    position,
                    json.dumps(result.model_dump(mode="json")),
                ),
            )

    def list_items(self, owner_id: str, run_id: str) -> list[ItemResult]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT i.result_json FROM eval_items i
                JOIN eval_runs r ON r.run_id = i.run_id
                WHERE i.run_id=? AND r.owner_id=?
                ORDER BY i.position ASC
                """,
                (run_id, owner_id),
            ).fetchall()
        results = [ItemResult.model_validate(json.loads(row["result_json"])) for row in rows]
        human = self.list_human(owner_id, run_id)
        by_item: dict[str, list[HumanEvaluation]] = {}
        for evaluation in human:
            by_item.setdefault(evaluation.item_id, []).append(evaluation)
        for result in results:
            result.human_evaluations = by_item.get(result.item_id, [])
        return results

    def get_item(self, owner_id: str, run_id: str, item_id: str) -> ItemResult | None:
        for result in self.list_items(owner_id, run_id):
            if result.item_id == item_id:
                return result
        return None

    # --------------------------------------------------------------------- human
    def save_human(self, owner_id: str, evaluation: HumanEvaluation) -> HumanEvaluation:
        if evaluation.run_id is None:
            raise EvaluationStoreError("human evaluation requires a run_id")
        with self._lock, self._connect() as conn:
            owned = conn.execute(
                "SELECT 1 FROM eval_runs WHERE run_id=? AND owner_id=?",
                (evaluation.run_id, owner_id),
            ).fetchone()
            if owned is None:
                raise EvaluationStoreError("run not found for this owner")
            conn.execute(
                """
                INSERT INTO eval_human
                    (run_id, item_id, reviewer, score, rubric_json, notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, item_id, reviewer) DO UPDATE SET
                    score=excluded.score, rubric_json=excluded.rubric_json,
                    notes=excluded.notes, updated_at=excluded.updated_at
                """,
                (
                    evaluation.run_id,
                    evaluation.item_id,
                    evaluation.reviewer,
                    evaluation.score,
                    json.dumps(evaluation.rubric_scores),
                    evaluation.notes,
                    evaluation.updated_at,
                ),
            )
        return evaluation

    def list_human(self, owner_id: str, run_id: str) -> list[HumanEvaluation]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT h.* FROM eval_human h
                JOIN eval_runs r ON r.run_id = h.run_id
                WHERE h.run_id=? AND r.owner_id=?
                ORDER BY h.item_id ASC, h.reviewer ASC
                """,
                (run_id, owner_id),
            ).fetchall()
        return [
            HumanEvaluation(
                run_id=row["run_id"],
                item_id=row["item_id"],
                reviewer=row["reviewer"],
                score=row["score"],
                rubric_scores=json.loads(row["rubric_json"] or "{}"),
                notes=row["notes"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def db_stats(self) -> dict[str, Any]:
        return {"path": str(self.db_path)}
