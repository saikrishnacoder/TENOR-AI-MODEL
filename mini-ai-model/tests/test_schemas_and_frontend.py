"""Schema contracts, error envelope shape and frontend accessibility."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mie.models.schemas import (
    CatalogEntryResponse,
    ComponentCheck,
    DiskInfo,
    ErrorBody,
    GpuDevice,
    GpuInfo,
    HealthResponse,
    MemoryInfo,
    ModelRecord,
    RuntimeStatusResponse,
)


class TestSchemas:
    def test_health_round_trip(self) -> None:
        payload = {
            "status": "ok",
            "app_name": "Mini Intelligence Engine",
            "version": "0.2.0",
            "environment": "development",
            "started_at": "2026-12-13T10:00:00+00:00",
            "uptime_seconds": 1.5,
            "checked_at": "2026-12-13T10:00:01+00:00",
            "checks": {"database": {"status": "ok", "detail": "SQLite 3.x"}},
        }
        parsed = HealthResponse.model_validate(payload)
        assert parsed.checks["database"].status == "ok"

    def test_status_values_are_constrained(self) -> None:
        with pytest.raises(ValidationError):
            ComponentCheck(status="fine", detail="x")

    def test_positive_totals_required(self) -> None:
        with pytest.raises(ValidationError):
            MemoryInfo(total_gb=0, available_gb=0, used_percent=0)
        with pytest.raises(ValidationError):
            DiskInfo(path="D:/", total_gb=1, free_gb=0, used_percent=101)

    def test_gpu_device_requires_vram(self) -> None:
        with pytest.raises(ValidationError):
            GpuDevice(index=0, name="GPU", vram_total_mb=0)
        assert GpuInfo(available=False).devices == []

    def test_model_record_status_constrained(self) -> None:
        with pytest.raises(ValidationError):
            ModelRecord(
                id=1,
                name="m",
                path="p",
                size_bytes=1,
                status="ready",
                created_at="2026-12-13T10:00:00+00:00",
            )

    def test_runtime_status_constrained(self) -> None:
        with pytest.raises(ValidationError):
            RuntimeStatusResponse(
                device="tpu",
                device_reason="x",
                backend="none",
                backend_available=False,
                model_dir="m",
                threads=1,
                context_length=4096,
                gpu_available=False,
            )

    def test_catalog_entry_carries_licence(self) -> None:
        entry = CatalogEntryResponse.model_validate(
            {
                "model_id": "m",
                "display_name": "M",
                "family": "f",
                "params_b": 1,
                "quantization": "Q4_K_M",
                "format": "gguf",
                "size_bytes": 1,
                "licence_spdx": "MIT",
                "licence_url": "https://example.com/l",
                "source_url": "https://example.com/m",
                "backend": "llamacpp",
            }
        )
        assert entry.licence_spdx == "MIT"
        assert entry.installed is False

    def test_error_body_shape(self) -> None:
        body = ErrorBody(code="model_not_found", message="missing")
        assert body.details == {}

    def test_api_payloads_match_models(self, client: TestClient) -> None:
        HealthResponse.model_validate(client.get("/api/v1/system/health").json())
        RuntimeStatusResponse.model_validate(client.get("/api/v1/runtime/status").json())


class TestFrontendAccessibility:
    @pytest.fixture()
    def html(self, client: TestClient) -> str:
        response = client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        return response.text

    def test_language_viewport_and_title(self, html: str) -> None:
        assert '<html lang="en">' in html
        assert 'name="viewport"' in html
        assert "<title>Mini AI Studio" in html

    def test_landmarks_and_headings(self, html: str) -> None:
        assert "<main" in html
        assert '<nav aria-label="Primary">' in html
        assert html.count("<h1") == 1

    def test_sections_are_labelled(self, html: str) -> None:
        for section in ("status", "hardware", "models", "playground"):
            assert f'id="{section}"' in html
            assert f'aria-labelledby="{section}-h"' in html

    def test_live_regions(self, html: str) -> None:
        assert 'aria-live="polite"' in html
        assert 'role="status"' in html
        assert 'role="img"' in html

    def test_playground_is_marked_unimplemented(self, html: str) -> None:
        assert "Not yet implemented" in html
        assert "Phase 2" in html or "Phase 3" in html

    def test_no_hardcoded_hardware_values(self, html: str) -> None:
        for fake in ("NVIDIA GeForce", "RTX", "6141"):
            assert fake not in html
