"""Verify the separated chat credential and the exact production checkpoint policy."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from mie.api.app import create_app
from mie.api.rate_limit import InferenceBudget
from mie.cli import main
from mie.context.store import SQLiteSessionStore
from mie.core.exceptions import LicenceNotAcceptedError, ModelIntegrityError
from mie.inference.types import GenerationResult, TokenStats
from mie.models.catalog import load_catalog
from mie.models.manager import ModelManager
from mie.models.release import REVIEWED_MODELS, require_reviewed_model
from tests.conftest import make_settings

MODEL = "qwen2.5-1.5b-instruct-q4_k_m"
ROUTE = "/v1/chat/completions"
KEY = "test-only-chat-key-never-deploy-123456"


def test_session_store_closes_handles_even_on_error(tmp_path: Path) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    store.initialize()
    with store._connect() as conn:
        conn.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")
    with pytest.raises(sqlite3.OperationalError), store._connect() as failed:
        failed.execute("SELECT * FROM missing_table")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        failed.execute("SELECT 1")


def test_local_studio_keeps_the_model_on_loopback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MIE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MIE_HOST", "0.0.0.0")
    monkeypatch.setenv("MIE_ALLOW_NON_LOCAL_BIND", "true")
    monkeypatch.setenv("MIE_CORS_ORIGINS", '["https://example.org"]')
    monkeypatch.setenv("MIE_INFERENCE_API_KEY", KEY)
    monkeypatch.setenv("MIE_STARTUP_MODEL", MODEL)
    serve = Mock()
    serve.return_value.started = True
    monkeypatch.setattr("uvicorn.Server", serve)
    assert main(["serve", "--local-studio", "--host", "0.0.0.0"]) == 2
    assert main(["serve", "--local-studio", "--reload"]) == 2
    serve.assert_not_called()
    assert main(["serve", "--local-studio", "--port", "0"]) == 0
    config = serve.call_args.args[0]
    settings = config.app.state.settings
    assert config.host == settings.host == "127.0.0.1"
    assert not config.proxy_headers and not config.access_log
    assert config.port > 0
    assert settings.enforce_release_policy and settings.require_token
    assert not settings.allow_non_local_bind and not settings.cors_origins
    assert settings.inference_api_key is None and settings.startup_model == MODEL


def test_reviewed_catalog_is_pinned() -> None:
    models = [m for m in load_catalog().models if m.download_available]
    assert {m.model_id for m in models} == set(REVIEWED_MODELS)
    for entry in models:
        require_reviewed_model(entry)
        tampered = entry.model_copy(deep=True)
        tampered.files[0].sha256 = "0" * 64
        with pytest.raises(LicenceNotAcceptedError):
            require_reviewed_model(tampered)
        with pytest.raises(LicenceNotAcceptedError):
            require_reviewed_model(entry.model_copy(update={"licence_spdx": "unknown"}))


def test_chat_is_opt_in(client: TestClient) -> None:
    assert client.post(ROUTE, json={}).status_code == 404


def test_inference_bridge_shares_the_budget_and_ignores_forwarded_ips(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path, inference_api_key=KEY, inference_requests_per_minute=1,
    )
    with TestClient(create_app(settings)) as first_worker, TestClient(create_app(settings)) as second_worker:
        headers = {"Authorization": "Bearer " + KEY}
        assert first_worker.post(ROUTE, json={}).status_code == 401
        first = first_worker.post(ROUTE, headers={**headers, "CF-Connecting-IP": "203.0.113.8"}, json={})
        second = second_worker.post(ROUTE, headers={**headers, "CF-Connecting-IP": "203.0.113.9"}, json={})
        assert first.status_code == 422
        assert second.status_code == 429
        assert second.json()["error"]["code"] == "rate_limited"
        assert second.headers["retry-after"]
        assert second_worker.get("/v1/models", headers=headers).status_code == 200


def test_inference_budget_serializes_concurrent_workers_and_expires(tmp_path: Path) -> None:
    path = tmp_path / "inference.db"
    budget = InferenceBudget(path, limit=3)
    budget.initialize()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: InferenceBudget(path, 3).reserve(now=100), range(8)))
    assert results.count(None) == 3
    assert results.count(60) == 5
    assert InferenceBudget(path, 3).reserve(now=159.8) == 1
    assert InferenceBudget(path, 3).reserve(now=160) is None


def test_inference_budget_failure_refuses_generation(tmp_path: Path, monkeypatch) -> None:
    app = create_app(make_settings(tmp_path, inference_api_key=KEY))
    run = Mock()
    monkeypatch.setattr(app.state.engine, "generate", run)
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.inference_budget, "reserve", Mock(side_effect=sqlite3.OperationalError))
        response = client.post(ROUTE, headers={"Authorization": "Bearer " + KEY}, json={})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "rate_limit_unavailable"
    run.assert_not_called()


def test_model_readiness_requires_inference_key_and_a_ready_model(tmp_path: Path, monkeypatch) -> None:
    app = create_app(make_settings(tmp_path, inference_api_key=KEY))
    headers = {"Authorization": "Bearer " + KEY}
    with TestClient(app) as client:
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers=headers).json()["data"] == []
        monkeypatch.setattr(app.state.manager, "_loaded", SimpleNamespace(model_id=MODEL))
        monkeypatch.setattr(app.state.engine, "is_model_ready", Mock(return_value=True))
        assert client.get("/v1/models", headers=headers).json()["data"][0]["id"] == MODEL
        monkeypatch.setattr(app.state.engine, "is_model_ready", Mock(return_value=False))
        assert client.get("/v1/models", headers=headers).json()["data"] == []


def test_production_forces_management_token(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, environment="production")
    assert settings.require_token


def test_unreviewed_startup_model_is_refused_without_downloading(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path, environment="production", startup_model="phi-3.5-mini-instruct-q4_k_m"
    )
    with pytest.raises(LicenceNotAcceptedError), TestClient(create_app(settings)):
        pytest.fail("An unreviewed startup model should never start the service")


def test_release_verifies_exact_bytes_before_loading(tmp_path: Path, monkeypatch) -> None:
    manager = ModelManager(make_settings(tmp_path, environment="production"))
    entry = manager.catalog.by_id(MODEL)
    assert entry is not None
    path = manager.model_dir / MODEL / entry.files[0].name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"modified")
    monkeypatch.setattr(manager, "_installation_ok", lambda entry: (True, "size matches"))
    monkeypatch.setattr(manager.lifecycle, "current", lambda _: "installed")
    monkeypatch.setattr(manager.lifecycle, "transition", Mock())
    with pytest.raises(ModelIntegrityError, match="checksum"):
        manager.load(MODEL)


def test_bridge_key_is_scoped_and_preserves_roles(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, inference_api_key=KEY))
    result = GenerationResult(
        model_id=MODEL,
        text="Got it",
        finish_reason="stop",
        stats=TokenStats(prompt_tokens=11, completion_tokens=2, total_tokens=13, duration_ms=2),
    )
    app.state.engine.generate = Mock(return_value=result)
    with TestClient(app) as client:
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Remember our chat."},
        ]
        request = {"model": MODEL, "messages": messages, "stream": False}
        headers = {"Authorization": "Bearer " + KEY}
        admin = {"Authorization": "Bearer " + app.state.token}
        page = client.get("/").text
        assert KEY not in page and app.state.token not in page
        assert client.post(ROUTE, json=request).status_code == 401
        assert client.post(ROUTE, json=request, headers=admin).status_code == 401
        assert client.get("/api/v1/models", headers=headers).status_code == 401
        assert client.get("/api/v1/models", headers=admin).status_code == 200
        assert (
            client.post(ROUTE, json={**request, "model": "other"}, headers=headers).status_code
            == 403
        )
        assert (
            client.post(ROUTE, json={**request, "stream": True}, headers=headers).status_code == 422
        )
        reply = client.post(ROUTE, json=request, headers=headers)
        assert reply.status_code == 200
        assert reply.headers["cache-control"] == "no-store"
        assert reply.json()["choices"][0]["message"] == {"role": "assistant", "content": "Got it"}
        assert reply.json()["usage"]["total_tokens"] == 13
        assert app.state.engine.generate.call_count == 1
        assert app.state.engine.generate.call_args.args[0] == messages
