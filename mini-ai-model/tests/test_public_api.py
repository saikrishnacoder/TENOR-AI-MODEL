"""Public REST API: canonical routes, request IDs, timeouts, CORS and task planning."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mie.api.app import create_app
from mie.inference.engine import InferenceEngine
from mie.models.catalog import Catalog
from mie.models.lifecycle import ModelState
from mie.models.manager import ModelManager
from mie.tasks.service import TaskService
from tests.conftest import make_settings
from tests.fake_backend import FakeBackend
from tests.support import catalog_of, fake_hardware, make_model

MODEL_ID = "tiny-public"
WEIGHTS = b"fake weights"


def _catalog() -> Catalog:
    model, _payload = make_model(model_id=MODEL_ID, payload=WEIGHTS)
    return catalog_of(model)


def _install(manager: ModelManager) -> None:
    manager.lifecycle.transition(MODEL_ID, ModelState.DOWNLOADING, detail="test")
    manager.lifecycle.transition(MODEL_ID, ModelState.INSTALLED, detail="test")
    directory: Path = manager.model_dir / MODEL_ID
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{MODEL_ID}.gguf").write_bytes(WEIGHTS)


def _build(
    tmp_path: Path, **overrides
) -> tuple[TestClient, FakeBackend, ModelManager, InferenceEngine, object]:
    settings = make_settings(tmp_path, **overrides)
    app = create_app(settings)
    backend = FakeBackend()
    manager = ModelManager(settings, catalog=_catalog(), hardware_provider=lambda: fake_hardware())
    engine = InferenceEngine(settings, manager, backend, hardware_provider=lambda: fake_hardware())
    manager.loader = engine
    app.state.manager = manager
    app.state.engine = engine
    app.state.settings = settings
    app.state.task_service = TaskService(settings, engine=engine)
    return TestClient(app), backend, manager, engine, app


def _wait_for_task(client: TestClient, owner_id: str, task_id: str) -> dict:
    deadline = time.monotonic() + 5.0
    body: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/tasks/{task_id}", params={"owner_id": owner_id})
        assert response.status_code == 200
        body = response.json()
        if body["status"] in ("succeeded", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"task did not finish: {body}")


def test_root_health_and_request_id_header(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")
    generated = response.headers["X-Request-ID"]
    assert len(generated) == 32

    honoured = client.get("/health", headers={"X-Request-ID": "client-trace-42"})
    assert honoured.headers["X-Request-ID"] == "client-trace-42"

    replaced = client.get("/health", headers={"X-Request-ID": "bad id with spaces"})
    assert replaced.headers["X-Request-ID"] != "bad id with spaces"
    assert len(replaced.headers["X-Request-ID"]) == 32


def test_versioned_health_matches_root(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    root = client.get("/health").json()
    versioned = client.get("/api/v1/health")
    assert versioned.status_code == 200
    assert versioned.json()["status"] == root["status"]


def test_models_load_and_unload_by_body(tmp_path: Path) -> None:
    client, _backend, manager, *_ = _build(tmp_path)
    _install(manager)
    listed = client.get("/api/v1/models")
    assert listed.status_code == 200
    assert MODEL_ID in listed.text

    loaded = client.post("/api/v1/models/load", json={"model_id": MODEL_ID})
    assert loaded.status_code == 200
    assert loaded.json()["model_id"] == MODEL_ID

    unloaded = client.post("/api/v1/models/unload", json={"model_id": MODEL_ID})
    assert unloaded.status_code == 200


def test_error_shape_includes_request_id_and_code(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    response = client.post(
        "/api/v1/models/load",
        json={"model_id": "missing-model"},
        headers={"X-Request-ID": "trace-err-1"},
    )
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert error["message"]
    assert isinstance(error["details"], dict)
    assert error["request_id"] == "trace-err-1"
    assert response.headers["X-Request-ID"] == "trace-err-1"


def test_validation_error_shape_rejects_unknown_fields(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    response = client.post("/api/v1/models/load", json={"model_id": MODEL_ID, "surprise": True})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"]["errors"]
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_generate_requires_model_then_completes_and_streams(tmp_path: Path) -> None:
    client, backend, manager, *_ = _build(tmp_path)
    missing = client.post("/api/v1/generate", json={"prompt": "hi"})
    assert missing.status_code == 409
    assert missing.json()["error"]["code"] == "model_not_loaded"

    _install(manager)
    assert client.post("/api/v1/models/load", json={"model_id": MODEL_ID}).status_code == 200
    backend.text = "hello from the public api"

    complete = client.post("/api/v1/generate", json={"prompt": "hi", "max_tokens": 16})
    assert complete.status_code == 200
    assert complete.json()["text"] == "hello from the public api"

    with client.stream("POST", "/api/v1/generate/stream", json={"prompt": "hi"}) as stream:
        body = "".join(stream.iter_text())
    assert stream.status_code == 200
    assert "hello" in body
    assert "data: [DONE]" in body


def test_memory_create_is_owner_scoped(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    created = client.post(
        "/api/v1/memory",
        json={"owner_id": "alice", "content": "Prefers dark mode", "category": "preference"},
    )
    assert created.status_code == 201
    record = created.json()
    assert record["owner_id"] == "alice"

    foreign = client.get(f"/api/v1/memory/memories/{record['id']}", params={"owner_id": "bob"})
    assert foreign.status_code == 404

    bad = client.post("/api/v1/memory", json={"owner_id": "alice", "content": "x", "extra": 1})
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "validation_error"


def test_knowledge_query_returns_structured_answer(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    response = client.post(
        "/api/v1/knowledge/query",
        json={"owner_id": "alice", "query": "What is in my documents?", "generate": False},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["owner_id"] == "alice"
    assert body["found"] is False
    assert body["answer_kind"] == "no_sources"
    assert body["model_generated"] is False
    assert body["retrieved_facts"] == []
    assert body["citations"] == []


def test_task_plan_requires_loaded_model(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    response = client.post(
        "/api/v1/tasks/plan", json={"owner_id": "alice", "goal": "Plan a small garden"}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "model_not_loaded"


def test_task_plan_runs_in_background_and_is_owner_scoped(tmp_path: Path) -> None:
    client, backend, manager, *_ = _build(tmp_path)
    _install(manager)
    assert client.post("/api/v1/models/load", json={"model_id": MODEL_ID}).status_code == 200
    backend.text = json.dumps(
        {
            "steps": [
                {"title": "Pick a destination", "detail": "Shortlist three cities."},
                {"title": "Book travel", "detail": "Compare trains and flights."},
                {"title": "Pack", "detail": "Make a checklist."},
            ]
        }
    )

    submitted = client.post(
        "/api/v1/tasks/plan",
        json={"owner_id": "alice", "goal": "Plan a weekend trip to Paris", "max_steps": 2},
    )
    assert submitted.status_code == 202
    record = submitted.json()
    assert record["status"] in ("queued", "running", "succeeded")
    assert record["owner_id"] == "alice"
    task_id = record["task_id"]

    finished = _wait_for_task(client, "alice", task_id)
    assert finished["status"] == "succeeded"
    assert finished["model_id"] == MODEL_ID
    assert finished["error"] is None
    assert [step["index"] for step in finished["plan"]] == [1, 2]
    assert finished["plan"][0]["title"] == "Pick a destination"
    assert finished["started_at"] and finished["finished_at"]

    foreign = client.get(f"/api/v1/tasks/{task_id}", params={"owner_id": "bob"})
    assert foreign.status_code == 404
    assert foreign.json()["error"]["code"] == "task_not_found"

    unknown = client.get("/api/v1/tasks/task_doesnotexist", params={"owner_id": "alice"})
    assert unknown.status_code == 404

    missing_owner = client.get(f"/api/v1/tasks/{task_id}")
    assert missing_owner.status_code == 422


def test_task_plan_marks_unparseable_output_failed(tmp_path: Path) -> None:
    client, backend, manager, *_ = _build(tmp_path)
    _install(manager)
    assert client.post("/api/v1/models/load", json={"model_id": MODEL_ID}).status_code == 200
    backend.text = "I would rather chat than plan."

    submitted = client.post(
        "/api/v1/tasks/plan", json={"owner_id": "alice", "goal": "Plan a small garden"}
    )
    assert submitted.status_code == 202
    finished = _wait_for_task(client, "alice", submitted.json()["task_id"])
    assert finished["status"] == "failed"
    assert finished["plan"] is None
    assert finished["error"]["code"] == "task_plan_failed"


def test_task_plan_request_validation(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    unknown_field = client.post(
        "/api/v1/tasks/plan",
        json={"owner_id": "alice", "goal": "Plan a garden", "run_shell": "rm -rf /"},
    )
    assert unknown_field.status_code == 422
    assert unknown_field.json()["error"]["code"] == "validation_error"

    blank_goal = client.post("/api/v1/tasks/plan", json={"owner_id": "alice", "goal": "  "})
    assert blank_goal.status_code == 422


def test_request_timeout_returns_504_with_request_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _backend, manager, engine, _app = _build(tmp_path, request_timeout_seconds=0.05)
    _install(manager)
    original_generate = engine.generate

    def slow_generate(*args, **kwargs):
        time.sleep(0.4)
        return original_generate(*args, **kwargs)

    monkeypatch.setattr(engine, "generate", slow_generate)
    response = client.post(
        "/api/v1/generate", json={"prompt": "hi"}, headers={"X-Request-ID": "slow-1"}
    )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "request_timeout"
    assert response.headers["X-Request-ID"] == "slow-1"


def test_cors_allows_only_configured_origins(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path, cors_origins=["http://localhost:5173"])
    allowed = client.options(
        "/api/v1/generate",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "POST" in allowed.headers["access-control-allow-methods"]

    cancel_preflight = client.options(
        "/api/v1/inference/stream/generation-1",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert cancel_preflight.status_code == 200
    assert "DELETE" in cancel_preflight.headers["access-control-allow-methods"]

    status_response = client.get(
        "/api/v1/inference/status", headers={"Origin": "http://localhost:5173"}
    )
    assert (
        status_response.headers["access-control-expose-headers"]
        == "X-Request-ID, X-Generation-ID"
    )

    denied = client.options(
        "/api/v1/generate",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in denied.headers


def test_cors_absent_by_default(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    response = client.options(
        "/api/v1/generate",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in response.headers


def test_openapi_documents_canonical_routes_without_admin_operations(tmp_path: Path) -> None:
    client, *_ = _build(tmp_path)
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    for route in (
        "/health",
        "/api/v1/health",
        "/api/v1/system/hardware",
        "/api/v1/models",
        "/api/v1/models/load",
        "/api/v1/models/unload",
        "/api/v1/generate",
        "/api/v1/generate/stream",
        "/api/v1/memory",
        "/api/v1/knowledge/query",
        "/api/v1/tasks/plan",
        "/api/v1/tasks/{task_id}",
    ):
        assert route in paths, route
    assert "delete" not in paths["/api/v1/models/load"]
    assert "put" not in paths["/api/v1/tasks/plan"]
