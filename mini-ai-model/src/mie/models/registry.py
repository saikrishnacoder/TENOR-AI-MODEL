"""SQLite registry: catalog definitions, installed copies, lifecycle and config.

The database stores facts about the catalog and this disk; it never stores
model weights. Lifecycle state is persisted here so a restart does not lose
which model was downloading, installed or failed.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mie.models.schemas import ModelRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS catalog_models (
    model_id      TEXT PRIMARY KEY,
    display_name  TEXT    NOT NULL,
    family        TEXT    NOT NULL,
    params_b      REAL    NOT NULL,
    quantization  TEXT,
    format        TEXT    NOT NULL,
    size_bytes    INTEGER NOT NULL,
    sha256        TEXT,
    licence_spdx  TEXT    NOT NULL,
    licence_url   TEXT    NOT NULL,
    source_url    TEXT    NOT NULL,
    min_ram_gb    REAL    NOT NULL DEFAULT 0,
    min_vram_mb   INTEGER NOT NULL DEFAULT 0,
    backend       TEXT    NOT NULL,
    context_length INTEGER NOT NULL DEFAULT 4096,
    version       TEXT    NOT NULL DEFAULT 'main',
    files_json    TEXT    NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS installations (
    model_id     TEXT NOT NULL REFERENCES catalog_models(model_id),
    path         TEXT NOT NULL,
    size_bytes   INTEGER NOT NULL,
    verified_at  TEXT,
    status       TEXT NOT NULL DEFAULT 'downloaded',
    sha256       TEXT,
    version      TEXT,
    licence_spdx TEXT,
    source_url   TEXT,
    installed_at TEXT,
    updated_at   TEXT,
    error_message TEXT,
    PRIMARY KEY (model_id)
);

CREATE TABLE IF NOT EXISTS model_state (
    model_id         TEXT PRIMARY KEY,
    state            TEXT    NOT NULL,
    detail           TEXT,
    bytes_downloaded INTEGER NOT NULL DEFAULT 0,
    total_bytes      INTEGER NOT NULL DEFAULT 0,
    updated_at       TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS model_config (
    model_id    TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS local_files (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    path        TEXT    NOT NULL,
    size_bytes  INTEGER NOT NULL DEFAULT 0,
    format      TEXT,
    status      TEXT    NOT NULL DEFAULT 'discovered',
    created_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_local_files_status ON local_files (status);
"""

# Columns added after the first release of each table: (table, column, DDL).
MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("catalog_models", "version", "version TEXT NOT NULL DEFAULT 'main'"),
    ("catalog_models", "files_json", "files_json TEXT NOT NULL DEFAULT '[]'"),
    ("installations", "sha256", "sha256 TEXT"),
    ("installations", "version", "version TEXT"),
    ("installations", "licence_spdx", "licence_spdx TEXT"),
    ("installations", "source_url", "source_url TEXT"),
    ("installations", "installed_at", "installed_at TEXT"),
    ("installations", "updated_at", "updated_at TEXT"),
    ("installations", "error_message", "error_message TEXT"),
)

INSTALL_STATUSES = ("missing", "downloaded", "loading", "loaded")
MODEL_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pt", ".onnx"}


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _ensure_columns(connection: sqlite3.Connection) -> None:
    """Add columns introduced after an older database file was created."""
    for table, column, ddl in MIGRATIONS:
        existing = {
            row["name"] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


class ModelRegistry:
    """SQLite store for the bundled catalog and what exists on this disk."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            _ensure_columns(connection)

    def ping(self) -> str:
        with self.connect() as connection:
            row = connection.execute("SELECT sqlite_version() AS version").fetchone()
        return row["version"]

    # ---- catalog ---------------------------------------------------------
    def sync_catalog(self, entries: list[dict[str, object]]) -> int:
        """Upsert catalog entries from ``catalog/models.json``; returns count."""
        with self.connect() as connection:
            for entry in entries:
                row = dict(entry)
                row.setdefault("version", "main")
                row.setdefault("files_json", "[]")
                connection.execute(
                    """
                    INSERT INTO catalog_models (
                        model_id, display_name, family, params_b, quantization, format,
                        size_bytes, sha256, licence_spdx, licence_url, source_url,
                        min_ram_gb, min_vram_mb, backend, context_length, version, files_json
                    ) VALUES (
                        :model_id, :display_name, :family, :params_b, :quantization, :format,
                        :size_bytes, :sha256, :licence_spdx, :licence_url, :source_url,
                        :min_ram_gb, :min_vram_mb, :backend, :context_length, :version,
                        :files_json
                    )
                    ON CONFLICT(model_id) DO UPDATE SET
                        display_name=excluded.display_name,
                        family=excluded.family,
                        params_b=excluded.params_b,
                        quantization=excluded.quantization,
                        format=excluded.format,
                        size_bytes=excluded.size_bytes,
                        sha256=excluded.sha256,
                        licence_spdx=excluded.licence_spdx,
                        licence_url=excluded.licence_url,
                        source_url=excluded.source_url,
                        min_ram_gb=excluded.min_ram_gb,
                        min_vram_mb=excluded.min_vram_mb,
                        backend=excluded.backend,
                        context_length=excluded.context_length,
                        version=excluded.version,
                        files_json=excluded.files_json
                    """,
                    row,
                )
        return len(entries)

    def catalog(self) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM catalog_models ORDER BY params_b, display_name"
            ).fetchall()

    def catalog_entry(self, model_id: str) -> sqlite3.Row | None:
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM catalog_models WHERE model_id = ?", (model_id,)
            ).fetchone()

    # ---- installations ---------------------------------------------------
    def record_installed(
        self,
        model_id: str,
        path: Path,
        size_bytes: int,
        *,
        verified_at: str | None = None,
        sha256: str | None = None,
        version: str | None = None,
        licence_spdx: str | None = None,
        source_url: str | None = None,
    ) -> None:
        now = utc_timestamp()
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO installations (
                    model_id, path, size_bytes, verified_at, status, sha256, version,
                    licence_spdx, source_url, installed_at, updated_at, error_message
                ) VALUES (?, ?, ?, ?, 'downloaded', ?, ?, ?, ?, ?, ?, NULL)
                ON CONFLICT(model_id) DO UPDATE SET
                    path=excluded.path,
                    size_bytes=excluded.size_bytes,
                    verified_at=excluded.verified_at,
                    status='downloaded',
                    sha256=COALESCE(excluded.sha256, installations.sha256),
                    version=COALESCE(excluded.version, installations.version),
                    licence_spdx=COALESCE(excluded.licence_spdx, installations.licence_spdx),
                    source_url=COALESCE(excluded.source_url, installations.source_url),
                    installed_at=COALESCE(installations.installed_at, excluded.installed_at),
                    updated_at=excluded.updated_at,
                    error_message=NULL
                """,
                (
                    model_id,
                    str(path),
                    size_bytes,
                    verified_at,
                    sha256,
                    version,
                    licence_spdx,
                    source_url,
                    now,
                    now,
                ),
            )

    def installed(self, model_id: str) -> sqlite3.Row | None:
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM installations WHERE model_id = ?", (model_id,)
            ).fetchone()

    def list_installed(self) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute("SELECT * FROM installations ORDER BY model_id").fetchall()

    def remove_installation(self, model_id: str) -> bool:
        with self.connect() as connection:
            cursor = connection.execute("DELETE FROM installations WHERE model_id = ?", (model_id,))
        return cursor.rowcount > 0

    def set_status(self, model_id: str, status: str) -> None:
        if status not in INSTALL_STATUSES:
            raise ValueError(f"unknown installation status: {status}")
        with self.connect() as connection:
            connection.execute(
                "UPDATE installations SET status = ?, updated_at = ? WHERE model_id = ?",
                (status, utc_timestamp(), model_id),
            )

    def update_verification(self, model_id: str, sha256: str, *, verified_at: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE installations SET sha256 = ?, verified_at = ?, updated_at = ? "
                "WHERE model_id = ?",
                (sha256, verified_at, verified_at, model_id),
            )

    def set_install_error(self, model_id: str, message: str | None) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE installations SET error_message = ?, updated_at = ? WHERE model_id = ?",
                (message, utc_timestamp(), model_id),
            )

    # ---- lifecycle state -------------------------------------------------
    def set_state(
        self,
        model_id: str,
        state: str,
        *,
        detail: str | None = None,
        bytes_downloaded: int | None = None,
        total_bytes: int | None = None,
    ) -> None:
        """Persist the lifecycle state; omitted progress fields keep their value."""
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT bytes_downloaded, total_bytes FROM model_state WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            downloaded = (
                bytes_downloaded
                if bytes_downloaded is not None
                else (existing["bytes_downloaded"] if existing else 0)
            )
            total = (
                total_bytes
                if total_bytes is not None
                else (existing["total_bytes"] if existing else 0)
            )
            connection.execute(
                """
                INSERT INTO model_state (
                    model_id, state, detail, bytes_downloaded, total_bytes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    state=excluded.state,
                    detail=excluded.detail,
                    bytes_downloaded=excluded.bytes_downloaded,
                    total_bytes=excluded.total_bytes,
                    updated_at=excluded.updated_at
                """,
                (
                    model_id,
                    state,
                    detail,
                    downloaded,
                    total,
                    utc_timestamp(),
                ),
            )

    def state(self, model_id: str) -> sqlite3.Row | None:
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM model_state WHERE model_id = ?", (model_id,)
            ).fetchone()

    def list_states(self) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute("SELECT * FROM model_state ORDER BY model_id").fetchall()

    def states_in(self, states: tuple[str, ...]) -> list[sqlite3.Row]:
        if not states:
            return []
        placeholders = ",".join("?" for _ in states)
        with self.connect() as connection:
            return connection.execute(
                f"SELECT * FROM model_state WHERE state IN ({placeholders})",
                states,
            ).fetchall()

    def clear_state(self, model_id: str) -> None:
        with self.connect() as connection:
            connection.execute("DELETE FROM model_state WHERE model_id = ?", (model_id,))

    # ---- per-model configuration ----------------------------------------
    def save_config(self, model_id: str, config: dict[str, Any]) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO model_config (model_id, config_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    config_json=excluded.config_json,
                    updated_at=excluded.updated_at
                """,
                (model_id, json.dumps(config, sort_keys=True), utc_timestamp()),
            )

    def load_config(self, model_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT config_json FROM model_config WHERE model_id = ?", (model_id,)
            ).fetchone()
        return json.loads(row["config_json"]) if row else None

    def remove_config(self, model_id: str) -> None:
        with self.connect() as connection:
            connection.execute("DELETE FROM model_config WHERE model_id = ?", (model_id,))

    # ---- loose files on disk (Phase 1 behaviour, kept) --------------------
    def register_local_file(self, connection: sqlite3.Connection, path: Path) -> None:
        stat = path.stat()
        connection.execute(
            """
            INSERT INTO local_files (name, path, size_bytes, format, status, created_at)
            VALUES (?, ?, ?, ?, 'discovered', ?)
            ON CONFLICT(name) DO UPDATE SET
                path=excluded.path,
                size_bytes=excluded.size_bytes,
                format=excluded.format,
                status='discovered'
            """,
            (
                path.stem,
                str(path),
                stat.st_size,
                path.suffix.lstrip(".") or None,
                utc_timestamp(),
            ),
        )

    def sync_from_directory(self, directory: Path, *, recursive: bool = False) -> int:
        """Register model files found in ``directory``; flag vanished rows missing."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        pattern = "**/*" if recursive else "*"
        files = sorted(
            path
            for path in directory.glob(pattern)
            if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES
        )

        with self.connect() as connection:
            for path in files:
                self.register_local_file(connection, path)

            rows = connection.execute("SELECT id, path FROM local_files").fetchall()
            for row in rows:
                if not Path(row["path"]).is_file():
                    connection.execute(
                        "UPDATE local_files SET status = 'missing' WHERE id = ?", (row["id"],)
                    )
        return len(files)

    def list_local_files(self) -> list[ModelRecord]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT id, name, path, size_bytes, format, status, created_at "
                "FROM local_files ORDER BY name"
            ).fetchall()
        return [
            ModelRecord(
                id=row["id"],
                name=row["name"],
                path=row["path"],
                size_bytes=row["size_bytes"],
                format=row["format"],
                status=row["status"],
                created_at=parse_timestamp(row["created_at"]),
            )
            for row in rows
        ]
