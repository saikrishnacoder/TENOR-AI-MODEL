"""Runtime routes: active backend, device, loaded model and readiness."""

from __future__ import annotations

from fastapi import APIRouter, Request

from mie.models.schemas import RuntimeStatusResponse
from mie.runtime.status import runtime_status

router = APIRouter(prefix="/api/v1/runtime", tags=["runtime"])


@router.get(
    "/status",
    response_model=RuntimeStatusResponse,
    summary="Selected device, backend availability and load state",
)
def status(request: Request) -> RuntimeStatusResponse:
    payload = runtime_status(
        request.app.state.settings,
        engine=request.app.state.engine,
        manager=request.app.state.manager,
    )
    return RuntimeStatusResponse.model_validate(payload)
