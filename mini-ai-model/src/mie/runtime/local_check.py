"""Read-only checks for a local Studio installation, safe to share with support."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import TypedDict

from pydantic_settings import SettingsError

from mie.config.settings import Settings
from mie.core.exceptions import MieError
from mie.inference.llamacpp import build_backend
from mie.models.catalog import CatalogModel, load_catalog
from mie.models.manager import manifest_digest
from mie.models.release import require_reviewed_model
from mie.models.schemas import ModelConfig
from mie.utils.paths import file_sha256, safe_join


class LocalReport(TypedDict):
    ready: bool
    model: str | None
    checks: dict[str, str]


def local_studio_settings() -> Settings:
    """Apply exactly the same restrictions for preflight and local startup."""
    settings = Settings(
        environment="production",
        host="127.0.0.1",
        allow_non_local_bind=False,
        allowed_hosts=["127.0.0.1", "localhost"],
        cors_origins=[],
        require_token=True,
        inference_api_key=None,
    )
    if not settings.startup_model:
        settings.startup_model = "qwen2.5-1.5b-instruct-q4_k_m"
    return settings


def token_status(settings: Settings) -> str:
    """Return a non-sensitive diagnostic for the local Studio credential."""
    try:
        return _check_token(settings)
    except (OSError, UnicodeError, ValueError):
        return "unreadable"


def _check_token(settings: Settings) -> str:
    path = settings.token_path
    if path.is_symlink():
        return "unsafe_path"
    if not path.exists():
        return "created_on_start" if os.access(path.parent, os.W_OK) else "unwritable"
    if not path.is_file() or path.stat().st_size > 4096:
        return "invalid"
    if os.name != "nt" and path.stat().st_mode & 0o077:
        return "unsafe_permissions"
    token = path.read_text(encoding="utf-8").strip()
    if len(token) < 32 or not token.isascii() or not token.isprintable() or " " in token:
        return "invalid"
    return "ok"


def _installation_status(db: sqlite3.Connection, model: CatalogModel) -> str:
    row = db.execute(
        """SELECT s.state, i.sha256, i.version, i.licence_spdx, i.source_url,
                  i.verified_at, i.size_bytes, c.config_json
           FROM installations i JOIN model_state s USING (model_id)
           LEFT JOIN model_config c USING (model_id) WHERE i.model_id=?""",
        (model.model_id,),
    ).fetchone()
    if not row:
        return "not_installed"
    if row["state"] not in {"ready", "installed"}:
        return "not_ready"
    expected = manifest_digest([(file.name, file.sha256 or "") for file in model.files])
    if (
        row["sha256"] != expected
        or row["version"] != model.version
        or row["licence_spdx"] != model.licence_spdx
        or row["source_url"] != model.source_url
        or not row["verified_at"]
        or row["size_bytes"] != model.size_bytes
    ):
        return "metadata_mismatch"
    if row["config_json"] is not None:
        try:
            config = ModelConfig.model_validate_json(row["config_json"])
        except ValueError:
            return "invalid_config"
        if config.context_length > model.context_length:
            return "invalid_config"
    return "ok"


def _database_status(
    path: Path, tables: set[str], checks: dict[str, str], model: CatalogModel | None = None
) -> str:
    """Inspect existing databases directly. Store constructors may migrate or recover data."""
    if not path.is_file():
        return "missing"
    uri = path.absolute().as_uri() + "?mode=ro"
    # An idle WAL database can otherwise gain new -wal and -shm files on a read.
    # Never use immutable mode to examine a live WAL, which could hide committed rows.
    if not Path(f"{path}-wal").exists() and not Path(f"{path}-journal").exists():
        uri += "&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        existing = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if not tables.issubset(existing):
            return "missing_tables"
        if db.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
            return "integrity_error"
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            return "foreign_key_error"
        if model is not None:
            checks["installation"] = _installation_status(db, model)
        if not os.access(path, os.W_OK) or not os.access(path.parent, os.W_OK):
            return "unwritable"
        return "ok"


def check_local() -> LocalReport:
    """Check persisted state without loading weights, opening a listener or sending a prompt."""
    checks: dict[str, str] = {}
    report: LocalReport = {"ready": False, "model": None, "checks": checks}
    try:
        settings = local_studio_settings()
    except (MieError, SettingsError, ValueError, OSError, RuntimeError):
        # Configuration exceptions can include raw environment values or local paths.
        checks["configuration"] = "invalid"
        return report
    checks["configuration"] = "ok"
    checks["studio_token"] = token_status(settings)
    try:
        _, error = build_backend()
        checks["backend"] = "ok" if error is None else "unavailable"
    except (ImportError, OSError, RuntimeError, AttributeError):
        checks["backend"] = "unavailable"

    model = None
    try:
        entry = load_catalog().by_id(settings.startup_model or "")
        if entry is None:
            checks["checkpoint"] = "unreviewed"
        else:
            require_reviewed_model(entry)
            report["model"] = entry.model_id
            model = entry
            file = model.files[0]
            path = safe_join(settings.model_directory, model.model_id, file.name)
            if not path.is_file():
                checks["checkpoint"] = "missing"
            elif path.stat().st_size != file.size_bytes:
                checks["checkpoint"] = "size_mismatch"
            elif file_sha256(path) != file.sha256:
                checks["checkpoint"] = "checksum_mismatch"
            else:
                checks["checkpoint"] = "ok"
    except MieError:
        checks["checkpoint"] = "unreviewed_or_unsafe"
    except (OSError, ValueError):
        checks["checkpoint"] = "unreadable"

    stores = {
        "registry": (
            settings.database_path,
            {"catalog_models", "installations", "model_state", "model_config", "local_files"},
        ),
        "sessions": (settings.session_database_path, {"sessions", "messages"}),
        "memory": (settings.memory_database_path, {"memories", "memory_settings"}),
        "knowledge": (settings.knowledge_database_path, {"documents", "chunks", "chunks_fts"}),
        "tools": (
            settings.tool_database_path,
            {"tool_permissions", "tool_directories", "tool_approvals", "tool_audit"},
        ),
        "tasks": (settings.tasks_database_path, {"tasks"}),
        "training": (
            settings.training_database_path,
            {"training_datasets", "training_runs", "training_checkpoints", "training_logs"},
        ),
        "evaluation": (
            settings.evaluation_database_path,
            {"eval_datasets", "eval_runs", "eval_items", "eval_human"},
        ),
    }
    checks["installation"] = "not_checked"
    for name, (path, tables) in stores.items():
        try:
            checks[name] = _database_status(
                path, tables, checks, model if name == "registry" else None
            )
        except (sqlite3.Error, OSError, ValueError):
            checks[name] = "unreadable"
    report["ready"] = all(status in {"ok", "created_on_start"} for status in checks.values())
    return report
