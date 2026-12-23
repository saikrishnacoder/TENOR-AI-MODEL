"""Inference API: status, completion, validation and SSE streaming."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi.testclient import TestClient

from mie.api.app import create_app
from mie.inference.engine import InferenceEngine
from mie.models.catalog import Catalog
from mie.models.lifecycle import ModelState
from mie.models.manager import ModelManager
from tests.conftest import make_settings
from tests.fake_backend import FakeBackend
from tests.support import catalog_of, fake_hardware, make_model

MODEL_ID = "tiny-inference"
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


def _client(tmp_path: Path) -> tuple[TestClient, FakeBackend, ModelManager]:
    settings = make_settings(tmp_path)
    app = create_app(settings)
    backend = FakeBackend()
    manager = ModelManager(
        settings,
        catalog=_catalog(),
        hardware_provider=lambda: fake_hardware(),
    )
    engine = InferenceEngine(
        settings,
        manager,
        backend,
        hardware_provider=lambda: fake_hardware(),
    )
    manager.loader = engine
    app.state.manager = manager
    app.state.engine = engine
    app.state.settings = settings
    return TestClient(app), backend, manager


def test_status_reports_backend_and_loaded_model(tmp_path: Path) -> None:
    client, _backend, manager = _client(tmp_path)
    body = client.get("/api/v1/inference/status").json()
    assert body["backend"] == "fake"
    assert body["backend_available"] is True
    assert body["loaded_model"] is None

    _install(manager)
    manager.load(MODEL_ID)
    body = client.get("/api/v1/inference/status").json()
    assert body["loaded_model"] == MODEL_ID
    assert body["device"] == "cpu"


def test_complete_requires_a_loaded_model(tmp_path: Path) -> None:
    client, _backend, _manager = _client(tmp_path)
    response = client.post("/api/v1/inference/complete", json={"prompt": "hello"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "model_not_loaded"


def test_complete_returns_text_and_statistics(tmp_path: Path) -> None:
    client, backend, manager = _client(tmp_path)
    _install(manager)
    manager.load(MODEL_ID)

    response = client.post(
        "/api/v1/inference/complete",
        json={"prompt": "say hello", "max_tokens": 32, "temperature": 0.2, "top_p": 0.9},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == backend.text
    assert body["stats"]["completion_tokens"] > 0
    assert body["stats"]["duration_ms"] >= 0
    assert body["finish_reason"] == "stop"
    assert backend.calls[-1][2].max_tokens == 32
    assert backend.calls[-1][2].temperature == 0.2


def test_complete_rejects_out_of_range_sampling(tmp_path: Path) -> None:
    client, _backend, manager = _client(tmp_path)
    _install(manager)
    manager.load(MODEL_ID)

    assert (
        client.post(
            "/api/v1/inference/complete", json={"prompt": "hi", "max_tokens": 0}
        ).status_code
        == 422
    )
    assert (
        client.post("/api/v1/inference/complete", json={"prompt": "hi", "top_p": 0}).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/inference/complete", json={"prompt": "hi", "temperature": 3}
        ).status_code
        == 422
    )


def test_stream_emits_tokens_then_done(tmp_path: Path) -> None:
    client, backend, manager = _client(tmp_path)
    _install(manager)
    manager.load(MODEL_ID)

    with client.stream("POST", "/api/v1/inference/stream", json={"prompt": "go"}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers.get("x-generation-id")
        lines = [line for line in response.iter_lines() if line]

    payloads = [line[len("data: ") :] for line in lines if line.startswith("data: ")]
    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(payload) for payload in payloads[:-1]]
    assert "".join(chunk.get("delta", "") for chunk in chunks) == backend.text + " "
    assert chunks[-1]["done"] is True
    assert chunks[-1]["stats"]["completion_tokens"] > 0


def test_stream_reports_backend_failure_as_an_error_event(tmp_path: Path) -> None:
    client, backend, manager = _client(tmp_path)
    _install(manager)
    manager.load(MODEL_ID)
    backend.fail_generate = RuntimeError("segfault in the backend")

    with client.stream("POST", "/api/v1/inference/stream", json={"prompt": "go"}) as response:
        lines = [line for line in response.iter_lines() if line]

    assert any(line.startswith("event: error") for line in lines)
    error = next(line for line in lines if line.startswith("data: ") and "error" in line)
    body = json.loads(error[len("data: ") :])
    assert body["error"]["code"] == "inference_error"
    assert "segfault" in body["error"]["message"]


def test_cancel_active_stream_sets_its_cancellation_event(tmp_path: Path) -> None:
    client, _backend, _manager = _client(tmp_path)
    generation_id = "generation-test"
    cancellation = threading.Event()
    client.app.state.inference_cancellations[generation_id] = cancellation

    response = client.delete(f"/api/v1/inference/stream/{generation_id}")

    assert response.status_code == 202
    assert response.json() == {"generation_id": generation_id, "cancelled": True}
    assert cancellation.is_set()


def test_cancel_unknown_stream_returns_404(tmp_path: Path) -> None:
    client, _backend, _manager = _client(tmp_path)

    response = client.delete("/api/v1/inference/stream/no-such-generation")

    assert response.status_code == 404
