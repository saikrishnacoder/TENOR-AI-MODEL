"""Task planning routes: submit a goal, poll the persisted plan."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request, status

from mie.tasks.schemas import TaskPlanRequest, TaskRecord
from mie.tasks.service import TaskService

router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"])


def _service(request: Request) -> TaskService:
    return request.app.state.task_service


@router.post(
    "/plan",
    response_model=TaskRecord,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a goal for planning with the loaded model",
    description=(
        "Accepts a goal, persists a queued task and returns immediately. A background "
        "worker asks the loaded local model for a JSON step plan; poll GET /tasks/{task_id} "
        "for the result. Planning requires a ready model and fails with 409 otherwise."
    ),
)
def plan_task(payload: TaskPlanRequest, request: Request) -> TaskRecord:
    return _service(request).submit(payload)


@router.get(
    "/{task_id}",
    response_model=TaskRecord,
    summary="Read one task and its plan",
    description="Returns the task only to the owner that created it; other owners get 404.",
)
def get_task(
    task_id: str,
    request: Request,
    owner_id: Annotated[str, Query(min_length=1, max_length=128)],
) -> TaskRecord:
    return _service(request).get(owner_id, task_id)
