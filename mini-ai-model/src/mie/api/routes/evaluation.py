"""Evaluation and benchmarking routes.

Datasets and runs are owner-scoped; another owner's ids behave as missing. A
run is planned on creation and starts only on an explicit start call. Model
quality, measured metrics and human evaluation are returned in separate fields.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Query, Request, status
from fastapi.responses import FileResponse

from mie.evaluation.manager import EvaluationManager
from mie.evaluation.schemas import (
    BenchmarkReport,
    DatasetRegistrationRequest,
    DatasetSummary,
    EvaluationDataset,
    EvaluationRun,
    EvaluationRunRequest,
    EvaluationStatus,
    ExportResult,
    HumanEvaluation,
    HumanEvaluationRequest,
    ItemResult,
    RegressionReport,
    RunComparison,
)

router = APIRouter(prefix="/api/v1/evaluation", tags=["evaluation"])


def _evaluation(request: Request) -> EvaluationManager:
    return request.app.state.evaluation


@router.get("/status", response_model=EvaluationStatus)
def evaluation_status(
    request: Request, owner_id: str = Query(..., min_length=1)
) -> EvaluationStatus:
    return _evaluation(request).status(owner_id)


@router.get("/datasets", response_model=list[DatasetSummary])
def list_datasets(request: Request, owner_id: str | None = None) -> list[DatasetSummary]:
    return _evaluation(request).list_datasets(owner_id)


@router.post(
    "/datasets",
    response_model=DatasetSummary,
    status_code=status.HTTP_201_CREATED,
)
def register_dataset(payload: DatasetRegistrationRequest, request: Request) -> DatasetSummary:
    return _evaluation(request).register_dataset(payload)


@router.get("/datasets/{dataset_id}", response_model=EvaluationDataset)
def get_dataset(dataset_id: str, request: Request, owner_id: str) -> EvaluationDataset:
    return _evaluation(request).get_dataset(owner_id, dataset_id)


@router.post("/runs", response_model=EvaluationRun, status_code=status.HTTP_201_CREATED)
def create_run(payload: EvaluationRunRequest, request: Request) -> EvaluationRun:
    return _evaluation(request).create_run(payload)


@router.get("/runs", response_model=list[EvaluationRun])
def list_runs(
    request: Request,
    owner_id: str = Query(..., min_length=1),
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[EvaluationRun]:
    return _evaluation(request).list_runs(owner_id, limit=limit)


@router.get("/runs/{run_id}", response_model=EvaluationRun)
def get_run(run_id: str, request: Request, owner_id: str) -> EvaluationRun:
    return _evaluation(request).get_run(owner_id, run_id)


@router.post("/runs/{run_id}/start", response_model=EvaluationRun)
def start_run(
    run_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    owner_id: str,
    wait: bool = False,
) -> EvaluationRun:
    manager = _evaluation(request)
    queued = manager.queue_run(owner_id, run_id)
    if wait:
        return manager.process_run(owner_id, run_id)
    background_tasks.add_task(manager.process_run, owner_id, run_id)
    return queued


@router.get("/runs/{run_id}/items", response_model=list[ItemResult])
def get_items(run_id: str, request: Request, owner_id: str) -> list[ItemResult]:
    return _evaluation(request).get_items(owner_id, run_id)


@router.get("/runs/{run_id}/report", response_model=BenchmarkReport)
def get_report(run_id: str, request: Request, owner_id: str) -> BenchmarkReport:
    return _evaluation(request).get_report(owner_id, run_id)


@router.post(
    "/runs/{run_id}/items/{item_id}/human-evaluation",
    response_model=HumanEvaluation,
    status_code=status.HTTP_201_CREATED,
)
def add_human_evaluation(
    run_id: str,
    item_id: str,
    payload: HumanEvaluationRequest,
    request: Request,
    owner_id: str,
) -> HumanEvaluation:
    return _evaluation(request).add_human_evaluation(owner_id, run_id, item_id, payload)


@router.get("/runs/{run_id}/human-evaluations", response_model=list[HumanEvaluation])
def list_human_evaluations(run_id: str, request: Request, owner_id: str) -> list[HumanEvaluation]:
    return _evaluation(request).list_human_evaluations(owner_id, run_id)


@router.get("/compare", response_model=RunComparison)
def compare_runs(
    request: Request,
    owner_id: str,
    baseline_run_id: str,
    candidate_run_id: str,
) -> RunComparison:
    return _evaluation(request).compare_runs(owner_id, baseline_run_id, candidate_run_id)


@router.get("/regression", response_model=RegressionReport)
def check_regression(
    request: Request,
    owner_id: str,
    candidate_run_id: str,
    baseline_run_id: str | None = None,
    tolerance: Annotated[float, Query(gt=0.0, le=1.0)] = 0.05,
) -> RegressionReport:
    return _evaluation(request).check_regression(
        owner_id,
        candidate_run_id,
        baseline_run_id=baseline_run_id,
        tolerance=tolerance,
    )


@router.get("/runs/{run_id}/export")
def export_results(
    run_id: str,
    request: Request,
    owner_id: str,
    fmt: Literal["json", "csv"] = Query("json", alias="format"),
) -> FileResponse:
    result: ExportResult = _evaluation(request).export_results(owner_id, run_id, fmt=fmt)
    return FileResponse(
        path=result.path,
        media_type=result.media_type,
        filename=result.filename,
    )
