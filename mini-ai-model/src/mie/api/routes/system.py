"""System routes: health, hardware, models, catalog and resources."""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime

from fastapi import APIRouter, Request

from mie.hardware.detector import detect_hardware
from mie.models.schemas import (
    CatalogEntryResponse,
    CatalogResponse,
    ComponentCheck,
    HardwareResponse,
    HealthResponse,
    ModelListResponse,
    ResourceSnapshotResponse,
)
from mie.utils.time import utc_now

logger = logging.getLogger("mie.api.system")

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Service health and readiness")
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    checks: dict[str, ComponentCheck] = {}

    try:
        version = registry.ping()
        checks["database"] = ComponentCheck(
            status="ok", detail=f"SQLite {version} at {registry.database_path}"
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Database health check failed")
        checks["database"] = ComponentCheck(status="error", detail=str(exc))

    model_dir = settings.model_directory
    writable = model_dir.is_dir() and os.access(model_dir, os.W_OK)
    checks["model_directory"] = ComponentCheck(
        status="ok" if writable else "degraded",
        detail=f"{model_dir} ({'writable' if writable else 'not writable'})",
    )

    catalog = request.app.state.catalog
    checks["catalog"] = ComponentCheck(
        status="ok" if catalog.models else "degraded",
        detail=f"{len(catalog.models)} catalog entries",
    )

    started_at = getattr(request.app.state, "started_at", time.time())
    overall = "ok" if all(check.status == "ok" for check in checks.values()) else "degraded"

    return HealthResponse(
        status=overall,
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        started_at=datetime.fromtimestamp(started_at, tz=UTC),
        uptime_seconds=round(max(0.0, time.time() - started_at), 3),
        checked_at=utc_now(),
        checks=checks,
    )


@router.get(
    "/hardware",
    response_model=HardwareResponse,
    summary="Detected CPU, memory, disk, GPU and CUDA facts",
)
def hardware(request: Request) -> HardwareResponse:
    return detect_hardware(request.app.state.settings)


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="Model files present in the local model directory",
)
def models(request: Request) -> ModelListResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    records = registry.list_local_files()
    return ModelListResponse(
        model_dir=str(settings.model_directory),
        count=len(records),
        models=records,
    )


@router.get(
    "/catalog",
    response_model=CatalogResponse,
    summary="Curated models with licence, size and hardware requirements",
)
def catalog(request: Request) -> CatalogResponse:
    registry = request.app.state.registry
    state_catalog = request.app.state.catalog
    installed = {row["model_id"] for row in registry.list_installed()}
    rows = registry.catalog()
    by_id = {row["model_id"]: row for row in rows}
    entries = []
    for row in rows:
        entry = CatalogEntryResponse(**dict(row), installed=row["model_id"] in installed)
        entries.append(entry)
    # Catalog entries synced by a newer bundled file but removed from the DB
    # (fresh database) still appear; entries only in the bundled file are added.
    known = set(by_id)
    for model in state_catalog.models:
        if model.model_id not in known:
            entries.append(
                CatalogEntryResponse(**model.model_dump(), installed=model.model_id in installed)
            )
    entries.sort(key=lambda entry: (entry.params_b, entry.display_name))
    return CatalogResponse(
        count=len(entries),
        recommended=[model.model_id for model in state_catalog.recommended()],
        models=entries,
    )


@router.get(
    "/resources",
    response_model=ResourceSnapshotResponse,
    summary="Current process and machine resource usage",
)
def resources(request: Request) -> ResourceSnapshotResponse:
    from mie.core.monitoring import snapshot_resources

    snapshot = snapshot_resources(request.app.state.settings.data_dir)
    return ResourceSnapshotResponse(**snapshot.__dict__)
