"""Shared pytest fixtures: isolated data directories and one app per test."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mie.api.app import create_app
from mie.config.settings import Settings
from mie.hardware.detector import clear_cache
from tests.support import FileServer, start_file_server, stop_file_server

pytest_plugins = ["tests.context_fixtures", "tests.memory_fixtures"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = PROJECT_ROOT / "test_tmp"


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """No ambient MIE_* variables leak between tests; hardware cache is fresh."""
    opt_in = {"MIE_RUN_INTEGRATION": os.environ.get("MIE_RUN_INTEGRATION")}
    for key in list(os.environ):
        if key.upper().startswith("MIE_"):
            monkeypatch.delenv(key, raising=False)
    for key, value in opt_in.items():
        if value is not None:
            monkeypatch.setenv(key, value)
    clear_cache()
    yield
    clear_cache()


def _safe_name(node_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", node_id).strip("_")
    return slug[-110:] or "test"


@pytest.fixture()
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Per-test scratch directory inside the project (sandbox-safe)."""
    path = SCRATCH_ROOT / _safe_name(request.node.nodeid)
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults: dict[str, object] = dict(
        data_dir=tmp_path / "data",
        database_filename="test-mie.db",
        hardware_cache_seconds=0.0,
        nvidia_smi_timeout_seconds=5.0,
        log_level="WARNING",
        environment="test",
        allowed_hosts=["testserver", "127.0.0.1", "localhost"],
    )
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture()
def client(settings: Settings) -> TestClient:
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def file_server() -> FileServer:
    server, base_url = start_file_server()
    server.base_url = base_url  # type: ignore[attr-defined]
    yield server
    stop_file_server(server)
