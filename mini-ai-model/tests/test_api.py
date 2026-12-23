"""API contract: endpoints, schemas, error shape and security middleware."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

HEALTH_KEYS = {
    "status",
    "app_name",
    "version",
    "environment",
    "started_at",
    "uptime_seconds",
    "checked_at",
    "checks",
}
HARDWARE_KEYS = {"captured_at", "os", "python", "git", "cpu", "memory", "disk", "gpu", "torch"}


class TestHealth:
    def test_health_contract(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/health")
        assert response.status_code == 200
        body = response.json()
        assert set(body) == HEALTH_KEYS
        assert body["status"] == "ok"
        assert body["environment"] == "test"
        assert body["app_name"] == "Mini Intelligence Engine"
        assert body["version"].startswith("0.2.")
        assert set(body["checks"]) == {"database", "model_directory", "catalog"}
        assert all(check["status"] == "ok" for check in body["checks"].values())

    def test_degraded_when_catalog_missing(self, client: TestClient) -> None:
        client.app.state.catalog = type(client.app.state.catalog)(models=[])
        body = client.get("/api/v1/system/health").json()
        assert body["status"] == "degraded"
        assert body["checks"]["catalog"]["status"] == "degraded"


class TestHardware:
    def test_contract(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/hardware")
        assert response.status_code == 200
        body = response.json()
        assert set(body) == HARDWARE_KEYS
        assert body["os"]["system"] == "Windows"
        assert body["python"]["version"].startswith("3.")
        assert body["memory"]["total_gb"] > 0
        assert body["cpu"]["logical_cores"] >= 1

    def test_gpu_is_honest(self, client: TestClient) -> None:
        gpu = client.get("/api/v1/system/hardware").json()["gpu"]
        if gpu["available"]:
            assert gpu["devices"] and all(d["vram_total_mb"] > 0 for d in gpu["devices"])
        else:
            assert gpu["reason"]


class TestModelsAndCatalog:
    def test_empty_model_directory(self, client: TestClient) -> None:
        body = client.get("/api/v1/system/models").json()
        assert body["count"] == 0 and body["models"] == []

    def test_models_endpoint_lists_scanned_files(self, client: TestClient) -> None:
        settings = client.app.state.settings
        (settings.model_directory / "local-model.gguf").write_bytes(b"\x00" * 512)
        client.app.state.registry.sync_from_directory(settings.model_directory)
        body = client.get("/api/v1/system/models").json()
        assert body["count"] == 1
        assert body["models"][0]["name"] == "local-model"
        assert body["models"][0]["format"] == "gguf"

    def test_catalog_lists_licences(self, client: TestClient) -> None:
        body = client.get("/api/v1/system/catalog").json()
        assert body["count"] >= 3
        assert body["recommended"] == ["qwen2.5-1.5b-instruct-q4_k_m"]
        entry = body["models"][0]
        assert entry["licence_spdx"]
        assert entry["licence_url"].startswith("https://")
        assert entry["installed"] is False

    def test_catalog_installed_flag_follows_registry(self, client: TestClient) -> None:
        client.app.state.registry.sync_catalog(
            [
                {
                    "model_id": "installed-model",
                    "display_name": "Installed",
                    "family": "x",
                    "params_b": 1.0,
                    "quantization": "Q4_K_M",
                    "format": "gguf",
                    "size_bytes": 10,
                    "sha256": None,
                    "licence_spdx": "MIT",
                    "licence_url": "https://example.com/licence",
                    "source_url": "https://example.com/m",
                    "min_ram_gb": 1,
                    "min_vram_mb": 0,
                    "backend": "llamacpp",
                    "context_length": 2048,
                }
            ]
        )
        client.app.state.registry.record_installed("installed-model", Path("m.gguf"), 10)
        body = client.get("/api/v1/system/catalog").json()
        entry = next(m for m in body["models"] if m["model_id"] == "installed-model")
        assert entry["installed"] is True


class TestResourcesAndRuntime:
    def test_resources_snapshot(self, client: TestClient) -> None:
        body = client.get("/api/v1/system/resources").json()
        assert body["system_ram_total_gb"] > 0
        assert body["logical_cores"] >= 1

    def test_runtime_status_reports_no_model(self, client: TestClient) -> None:
        expected = client.app.state.engine.status()
        body = client.get("/api/v1/runtime/status").json()
        assert body["loaded_model"] is None
        assert body["backend"] == expected.backend
        assert body["backend_available"] is expected.backend_available
        assert body["inference_ready"] is False
        assert body["model_state"] is None
        assert body["device"] in ("cpu", "cuda")
        assert body["device_reason"]


class TestErrorsAndDocs:
    def test_unknown_route_is_404(self, client: TestClient) -> None:
        assert client.get("/api/v1/system/nope").status_code == 404

    def test_openapi_lists_all_routes(self, client: TestClient) -> None:
        paths = client.get("/openapi.json").json()["paths"]
        assert "/api/v1/system/health" in paths
        assert "/api/v1/system/hardware" in paths
        assert "/api/v1/system/models" in paths
        assert "/api/v1/system/catalog" in paths
        assert "/api/v1/system/resources" in paths
        assert "/api/v1/runtime/status" in paths

    def test_docs_page(self, client: TestClient) -> None:
        assert client.get("/docs").status_code == 200


class TestStudio:
    def test_index_served_with_token_meta(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert "Mini AI Studio" in response.text
        assert 'name="mie-token"' in response.text

    def test_assets_served(self, client: TestClient) -> None:
        assert client.get("/css/main.css").status_code == 200
        assert client.get("/js/main.js").status_code == 200
        assert client.get("/assets/favicon.svg").status_code == 200

    def test_js_targets_the_real_api(self, client: TestClient) -> None:
        main_js = client.get("/js/main.js").text
        api_js = client.get("/js/api.js").text
        store_js = client.get("/js/store.js").text
        models_js = client.get("/js/views/models.js").text

        assert 'import { api, getLastRequestId } from "./api.js";' in main_js
        assert 'health: api("/health")' in main_js
        assert 'runtime: api("/api/v1/runtime/status"' in main_js
        assert 'hardware: api("/api/v1/system/hardware")' in main_js
        assert 'api("/api/v1/models")' in models_js
        assert "fetch(apiUrl(path, query)" in api_js
        assert 'meta[name="mie-token"]' in store_js
