"""Model manager API: listing, downloads, lifecycle, config and storage."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mie.api.app import create_app
from mie.config.settings import Settings
from mie.models.downloader import Downloader
from mie.models.manager import ModelManager
from tests.conftest import make_settings
from tests.support import FileServer, catalog_of, fake_hardware, make_model


def _client(settings: Settings, catalog, *, vram_mb: int | None = None) -> TestClient:
    app = create_app(settings)
    app.state.manager = ModelManager(
        settings,
        catalog=catalog,
        downloader=Downloader(timeout=10.0, chunk_bytes=4096),
        hardware_provider=lambda: fake_hardware(vram_mb=vram_mb),
    )
    return TestClient(app)


@pytest.mark.parametrize("missing", [False, True])
def test_restart_recovers_model_state(
    settings: Settings, file_server: FileServer, missing: bool
) -> None:
    model, payload = make_model(payload=b"weights", base_url=file_server.base_url)
    file_server.payloads[f"/{model.model_id}.gguf"] = payload
    catalog = catalog_of(model)
    with _client(settings, catalog) as client:
        manager = client.app.state.manager
        manager.download(model.model_id)
        manager.load(model.model_id)
        manager.reconcile_runtime()
        assert manager.state(model.model_id).value == "ready"
    if missing:
        (settings.model_directory / model.model_id / model.files[0].name).unlink()
    with _client(settings, catalog) as restarted:
        listing = restarted.get("/api/v1/models").json()
        assert listing["loaded_model"] is None
        assert listing["models"][0]["state"] == ("error" if missing else "installed")
        if not missing:
            loaded = restarted.post(f"/api/v1/models/{model.model_id}/load")
            assert loaded.status_code == 200
            assert loaded.json()["state"] == "ready"


def test_bundled_catalog_is_listed(client: TestClient) -> None:
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 4
    ids = {model["model_id"] for model in body["models"]}
    assert "qwen2.5-1.5b-instruct-q4_k_m" in ids
    first = body["models"][0]
    assert set(first) >= {
        "state",
        "licence_spdx",
        "source_url",
        "version",
        "download_available",
        "percent",
    }
    assert body["loaded_model"] is None
    assert body["model_dir"].endswith("models")

    with_download = [model for model in body["models"] if model["download_available"]]
    assert len(with_download) == 2, "only entries with a verified file source are downloadable"
    without = [model for model in body["models"] if not model["download_available"]]
    assert without and all(model["state"] == "not_installed" for model in without)


def test_detail_config_and_unknown_model(client: TestClient) -> None:
    model_id = "qwen2.5-1.5b-instruct-q4_k_m"
    detail = client.get(f"/api/v1/models/{model_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["files"][0]["sha256"]
    assert body["availability"]["can_download"] is True
    assert body["config"]["context_length"] > 0

    config = client.put(
        f"/api/v1/models/{model_id}/config",
        json={"context_length": 4096, "threads": 4, "gpu_layers": 10, "temperature": 0.3},
    )
    assert config.status_code == 200
    assert config.json()["gpu_layers"] == 10
    assert client.get(f"/api/v1/models/{model_id}/config").json()["threads"] == 4

    bad = client.put(f"/api/v1/models/{model_id}/config", json={"context_length": 9999999})
    assert bad.status_code == 422

    missing = client.get("/api/v1/models/not-a-model")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "model_not_found"


def test_lifecycle_errors_map_to_409(client: TestClient) -> None:
    model_id = "qwen2.5-0.5b-instruct-q4_k_m"
    load = client.post(f"/api/v1/models/{model_id}/load")
    assert load.status_code == 409
    assert load.json()["error"]["code"] == "model_lifecycle_error"

    verify = client.post(f"/api/v1/models/{model_id}/verify")
    assert verify.status_code == 409

    unload = client.post(f"/api/v1/models/{model_id}/unload")
    assert unload.status_code == 409


def test_undownloadable_entry_returns_409(settings: Settings) -> None:
    model, _ = make_model(model_id="no-source", payload=b"abc", url=None)
    client = _client(settings, catalog_of(model))
    with client:
        response = client.post("/api/v1/models/no-source/download")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "model_download_unavailable"


def test_download_load_verify_uninstall_over_http(
    settings: Settings, file_server: FileServer
) -> None:
    payload = bytes(range(256)) * 64  # 16 KiB
    model, payload = make_model(payload=payload, base_url=file_server.base_url)  # type: ignore[attr-defined]
    file_server.payloads[f"/{model.model_id}.gguf"] = payload
    client = _client(settings, catalog_of(model))

    with client:
        started = client.post(f"/api/v1/models/{model.model_id}/download")
        assert started.status_code == 202
        assert started.json()["model_id"] == model.model_id

        deadline = time.monotonic() + 20
        progress = started.json()
        while time.monotonic() < deadline:
            progress = client.get(f"/api/v1/models/{model.model_id}/download").json()
            if progress["state"] in ("installed", "error"):
                break
            time.sleep(0.05)
        assert progress["state"] == "installed", progress
        assert progress["percent"] == 100.0

        listed = client.get("/api/v1/models").json()
        assert listed["models"][0]["state"] == "installed"
        assert listed["models"][0]["installed"] is True

        verified = client.post(f"/api/v1/models/{model.model_id}/verify")
        assert verified.status_code == 200
        assert verified.json()["matched"] is True

        loaded = client.post(f"/api/v1/models/{model.model_id}/load")
        assert loaded.status_code == 200
        assert loaded.json()["state"] == "ready"
        assert loaded.json()["weights_in_memory"] is False
        assert loaded.json()["loader"] == "integrity-check"
        assert client.get("/api/v1/models").json()["loaded_model"] == model.model_id

        storage = client.get("/api/v1/models/storage").json()
        assert storage["total_bytes"] == len(payload)
        assert storage["models"][0]["state"] == "ready"
        assert storage["models"][0]["tracked"] is True

        discovered = client.post("/api/v1/models/discover").json()
        assert discovered["tracked"] == 1
        assert discovered["missing"] == []

        blocked = client.delete(f"/api/v1/models/{model.model_id}")
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "model_busy"

        unloaded = client.post(f"/api/v1/models/{model.model_id}/unload")
        assert unloaded.json()["state"] == "installed"
        assert unloaded.json()["weights_in_memory"] is False

        removed = client.delete(f"/api/v1/models/{model.model_id}")
        assert removed.status_code == 200
        assert removed.json()["state"] == "not_installed"
        assert removed.json()["removed_bytes"] == len(payload)

        detail = client.get(f"/api/v1/models/{model.model_id}").json()
        assert detail["state"] == "not_installed"
        assert detail["installed"] is False
        assert not (Path(storage["model_dir"]) / model.model_id).exists()


def test_storage_report_shape(settings: Settings, tmp_path: Path) -> None:
    model, _ = make_model(payload=b"abc")
    client = _client(settings, catalog_of(model), vram_mb=8192)
    with client:
        body = client.get("/api/v1/models/storage").json()
    assert body["exists"] is True
    assert body["models"][0]["model_id"] == model.model_id
    assert body["free_gb"] is not None
    assert body["quota_gb"] is None


def test_model_directory_is_configurable(tmp_path: Path) -> None:
    custom = tmp_path / "custom-models"
    settings = make_settings(tmp_path, model_dir=custom)
    model, _ = make_model(payload=b"abc")
    with _client(settings, catalog_of(model)) as client:
        body = client.get("/api/v1/models").json()
    assert body["model_dir"] == str(custom)
    assert custom.is_dir()


@pytest.mark.parametrize("path", ["/api/v1/models/storage", "/api/v1/models/discover"])
def test_static_routes_are_not_shadowed_by_model_id(path: str, client: TestClient) -> None:
    method = client.get if path.endswith("storage") else client.post
    assert method(path).status_code == 200
