"""Training laboratory routes: datasets, runs, checkpoints, logs, comparison, export.

Datasets and runs are owner-scoped; another owner's ids behave as missing. A
run is only planned on creation and only starts after an explicit start call.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse

from mie.training.manager import TrainingManager
from mie.training.schemas import (
    AdapterExport,
    AdapterExportRequest,
    BaseModelSpec,
    CheckpointList,
    ComparisonRequest,
    ComparisonResult,
    DatasetList,
    DatasetPreview,
    DatasetRecord,
    DatasetRightsRequest,
    HardwareAssessment,
    LogPage,
    RunCreateRequest,
    RunList,
    TrainingConfig,
    TrainingRun,
    TrainingStatus,
)

router = APIRouter(prefix="/api/v1/training", tags=["training"])

EXPORT_FILENAME = re.compile(r"^run_[0-9a-f]{12}-step-\d{5}\.zip$")


def _training(request: Request) -> TrainingManager:
    return request.app.state.training


@router.get("/status", response_model=TrainingStatus)
def training_status(request: Request) -> TrainingStatus:
    return _training(request).status()


@router.get("/base-models", response_model=list[BaseModelSpec])
def list_base_models(request: Request) -> list[BaseModelSpec]:
    return _training(request).base_models()


@router.post("/compatibility", response_model=HardwareAssessment)
def check_compatibility(config: TrainingConfig, request: Request) -> HardwareAssessment:
    return _training(request).assess(config)


@router.post(
    "/datasets",
    response_model=DatasetRecord,
    status_code=status.HTTP_201_CREATED,
)
async def register_dataset(
    request: Request,
    owner_id: Annotated[str, Form()],
    name: Annotated[str, Form()],
    licence: Annotated[str, Form()],
    source: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
    description: Annotated[str, Form()] = "",
    rights_confirmed: Annotated[bool, Form()] = False,
) -> DatasetRecord:
    manager = _training(request)
    limit = manager.settings.training_max_dataset_bytes
    content = await file.read(limit + 1)
    return manager.register_dataset(
        owner_id,
        name=name,
        filename=file.filename or "",
        content=content,
        licence=licence,
        source=source,
        description=description,
        rights_confirmed=rights_confirmed,
    )


@router.get("/datasets", response_model=DatasetList)
def list_datasets(request: Request, owner_id: str) -> DatasetList:
    return _training(request).list_datasets(owner_id)


@router.get("/datasets/{dataset_id}", response_model=DatasetRecord)
def get_dataset(dataset_id: str, request: Request, owner_id: str) -> DatasetRecord:
    return _training(request).get_dataset(owner_id, dataset_id)


@router.put("/datasets/{dataset_id}/rights", response_model=DatasetRecord)
def set_dataset_rights(
    dataset_id: str, body: DatasetRightsRequest, request: Request
) -> DatasetRecord:
    return _training(request).set_dataset_rights(dataset_id, body)


@router.post("/datasets/{dataset_id}/validate", response_model=DatasetRecord)
def validate_dataset(dataset_id: str, request: Request, owner_id: str) -> DatasetRecord:
    return _training(request).validate_dataset(owner_id, dataset_id)


@router.get("/datasets/{dataset_id}/preview", response_model=DatasetPreview)
def preview_dataset(
    dataset_id: str,
    request: Request,
    owner_id: str,
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
    style: Annotated[str, Query(pattern="^(chat|plain)$")] = "chat",
) -> DatasetPreview:
    return _training(request).preview_dataset(owner_id, dataset_id, limit=limit, style=style)


@router.post(
    "/runs",
    response_model=TrainingRun,
    status_code=status.HTTP_201_CREATED,
)
def create_run(body: RunCreateRequest, request: Request) -> TrainingRun:
    return _training(request).create_run(body)


@router.get("/runs", response_model=RunList)
def list_runs(request: Request, owner_id: str, dataset_id: str | None = None) -> RunList:
    return _training(request).list_runs(owner_id, dataset_id=dataset_id)


@router.get("/runs/{run_id}", response_model=TrainingRun)
def get_run(run_id: str, request: Request, owner_id: str) -> TrainingRun:
    return _training(request).get_run(owner_id, run_id)


@router.post(
    "/runs/{run_id}/start",
    response_model=TrainingRun,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_run(
    run_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    owner_id: str,
    wait: Annotated[bool, Query()] = False,
) -> TrainingRun:
    manager = _training(request)
    if wait:
        return manager.start_run(owner_id, run_id)
    queued = manager.queue_run(owner_id, run_id)
    background_tasks.add_task(manager.process_queued_run, owner_id, run_id)
    return queued


@router.get("/runs/{run_id}/checkpoints", response_model=CheckpointList)
def list_checkpoints(run_id: str, request: Request, owner_id: str) -> CheckpointList:
    return _training(request).list_checkpoints(owner_id, run_id)


@router.get("/runs/{run_id}/logs", response_model=LogPage)
def get_logs(
    run_id: str,
    request: Request,
    owner_id: str,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> LogPage:
    return _training(request).get_logs(owner_id, run_id, limit=limit, offset=offset)


@router.post("/runs/{run_id}/export", response_model=AdapterExport)
def export_adapter(run_id: str, body: AdapterExportRequest, request: Request) -> AdapterExport:
    return _training(request).export_adapter(
        body.owner_id, run_id, checkpoint_step=body.checkpoint_step
    )


@router.get("/runs/{run_id}/export/{filename}")
def download_export(run_id: str, filename: str, request: Request, owner_id: str) -> FileResponse:
    manager = _training(request)
    manager.require_dataset_rights(manager.get_run(owner_id, run_id))
    if not EXPORT_FILENAME.match(filename) or not filename.startswith(f"{run_id}-step-"):
        raise HTTPException(status_code=404, detail="Export not found")
    exports_dir = (Path(manager.root) / "exports").resolve()
    path = (exports_dir / filename).resolve()
    if path.parent != exports_dir or not path.is_file():
        raise HTTPException(status_code=404, detail="Export not found")
    return FileResponse(
        path,
        media_type="application/zip",
        filename=filename,
    )


@router.post("/compare", response_model=ComparisonResult)
def compare_runs(body: ComparisonRequest, request: Request) -> ComparisonResult:
    return _training(request).compare_runs(body)
