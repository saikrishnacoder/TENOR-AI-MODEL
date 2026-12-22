"""Registry storage: catalog metadata, installations, state, config, migration."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from mie.models.registry import ModelRegistry

LEGACY_SCHEMA = """
CREATE TABLE catalog_models (
    model_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, family TEXT NOT NULL,
    params_b REAL NOT NULL, quantization TEXT, format TEXT NOT NULL,
    size_bytes INTEGER NOT NULL, sha256 TEXT, licence_spdx TEXT NOT NULL,
    licence_url TEXT NOT NULL, source_url TEXT NOT NULL,
    min_ram_gb REAL NOT NULL DEFAULT 0, min_vram_mb INTEGER NOT NULL DEFAULT 0,
    backend TEXT NOT NULL, context_length INTEGER NOT NULL DEFAULT 4096
);
CREATE TABLE installations (
    model_id TEXT NOT NULL, path TEXT NOT NULL, size_bytes INTEGER NOT NULL,
    verified_at TEXT, status TEXT NOT NULL DEFAULT 'downloaded', PRIMARY KEY (model_id)
);
"""


def _entry(model_id: str = "tiny") -> dict[str, object]:
    return {
        "model_id": model_id,
        "display_name": "Tiny",
        "family": "test",
        "params_b": 0.1,
        "quantization": "Q4",
        "format": "gguf",
        "size_bytes": 1024,
        "sha256": None,
        "licence_spdx": "MIT",
        "licence_url": "https://example.invalid/l",
        "source_url": "https://example.invalid/s",
        "min_ram_gb": 1.0,
        "min_vram_mb": 0,
        "backend": "llamacpp",
        "context_length": 2048,
        "version": "1.0",
        "files_json": json.dumps([{"name": "tiny.gguf", "url": None, "size_bytes": 1024}]),
    }


def test_initialize_migrates_an_old_database(tmp_path: Path) -> None:
    database = tmp_path / "old.db"
    connection = sqlite3.connect(database)
    connection.executescript(LEGACY_SCHEMA)
    connection.execute(
        "INSERT INTO catalog_models VALUES "
        "('tiny','Tiny','test',0.1,'Q4','gguf',1024,NULL,'MIT','https://e/l','https://e/s',1,0,"
        "'llamacpp',2048)"
    )
    connection.execute(
        "INSERT INTO installations VALUES ('tiny','C:/models/tiny.gguf',1024,NULL,'downloaded')"
    )
    connection.commit()
    connection.close()

    registry = ModelRegistry(database)
    registry.initialize()

    with registry.connect() as conn:
        catalog_columns = {row["name"] for row in conn.execute("PRAGMA table_info(catalog_models)")}
        install_columns = {row["name"] for row in conn.execute("PRAGMA table_info(installations)")}
    assert {"version", "files_json"} <= catalog_columns
    assert {"sha256", "version", "installed_at", "error_message"} <= install_columns
    assert registry.catalog_entry("tiny")["display_name"] == "Tiny"
    assert registry.installed("tiny")["size_bytes"] == 1024


def test_catalog_sync_keeps_version_and_file_metadata(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "mie.db")
    registry.initialize()
    assert registry.sync_catalog([_entry()]) == 1
    # A second sync updates in place instead of duplicating.
    updated = _entry() | {"version": "2.0"}
    registry.sync_catalog([updated])

    rows = registry.catalog()
    assert len(rows) == 1
    assert rows[0]["version"] == "2.0"
    assert json.loads(rows[0]["files_json"])[0]["name"] == "tiny.gguf"


def test_installations_record_integrity_metadata(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "mie.db")
    registry.initialize()
    registry.sync_catalog([_entry()])
    registry.record_installed(
        "tiny",
        tmp_path / "models" / "tiny",
        1024,
        sha256="a" * 64,
        version="1.0",
        licence_spdx="MIT",
        source_url="https://example.invalid/s",
    )

    row = registry.installed("tiny")
    assert row["sha256"] == "a" * 64
    assert row["version"] == "1.0"
    assert row["installed_at"]

    registry.update_verification("tiny", "b" * 64, verified_at="2026-01-01T00:00:00+00:00")
    assert registry.installed("tiny")["sha256"] == "b" * 64
    registry.set_install_error("tiny", "boom")
    assert registry.installed("tiny")["error_message"] == "boom"
    assert registry.remove_installation("tiny") is True
    assert registry.installed("tiny") is None


def test_state_upsert_keeps_progress_when_detail_changes(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "mie.db")
    registry.initialize()
    registry.set_state("tiny", "downloading", detail="start", bytes_downloaded=10, total_bytes=100)
    registry.set_state("tiny", "downloading", detail="halfway")
    row = registry.state("tiny")
    assert row["bytes_downloaded"] == 10
    assert row["total_bytes"] == 100
    assert row["detail"] == "halfway"
    assert [r["model_id"] for r in registry.states_in(("downloading",))] == ["tiny"]
    assert registry.states_in(()) == []


def test_model_config_roundtrip(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "mie.db")
    registry.initialize()
    registry.save_config("tiny", {"context_length": 1024, "threads": 2})
    assert registry.load_config("tiny") == {"context_length": 1024, "threads": 2}
    registry.save_config("tiny", {"context_length": 2048, "threads": 4})
    assert registry.load_config("tiny") == {"context_length": 2048, "threads": 4}
    registry.remove_config("tiny")
    assert registry.load_config("tiny") is None


def test_directory_sync_marks_vanished_files_missing(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "mie.db")
    registry.initialize()
    models = tmp_path / "models"
    models.mkdir()
    present = models / "present.gguf"
    present.write_bytes(b"1234")
    gone = models / "gone.gguf"
    gone.write_bytes(b"5678")

    assert registry.sync_from_directory(models) == 2
    gone.unlink()
    registry.sync_from_directory(models)

    statuses = {record.name: record.status for record in registry.list_local_files()}
    assert statuses == {"present": "discovered", "gone": "missing"}
