"""Inference routes: status, completion and SSE streaming from the local model."""

from __future__ import annotations

import json
import threading
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from mie.inference.types import GenerationRequest, GenerationResponse, InferenceStatus

router = APIRouter(prefix="/api/v1/inference", tags=["inference"])


def _engine(request: Request):
    return request.app.state.engine


@router.get("/status", response_model=InferenceStatus)
def inference_status(request: Request) -> InferenceStatus:
    return _engine(request).status()


@router.post("/complete", response_model=GenerationResponse)
def complete(body: GenerationRequest, request: Request) -> GenerationResponse:
    engine = _engine(request)
    result = engine.generate(
        body.prompt,
        body.options(),
        system_prompt=body.system_prompt,
        model_id=body.model_id,
    )
    return GenerationResponse(
        model_id=result.model_id,
        text=result.text,
        finish_reason=result.finish_reason,
        stats=result.stats,
        device=result.device,
    )


@router.post("/stream")
def stream(body: GenerationRequest, request: Request) -> StreamingResponse:
    engine = _engine(request)
    cancel = threading.Event()
    generation_id = uuid4().hex
    registry = request.app.state.inference_cancellations
    registry_lock = request.app.state.inference_cancellations_lock
    with registry_lock:
        registry[generation_id] = cancel

    def generate() -> dict[str, str]:
        try:
            for chunk in engine.stream(
                body.prompt,
                body.options(),
                system_prompt=body.system_prompt,
                model_id=body.model_id,
                cancel=cancel,
            ):
                payload = chunk.model_dump_json(exclude_none=True)
                yield f"data: {payload}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            from mie.core.exceptions import MieError  # noqa: PLC0415

            code = exc.code if isinstance(exc, MieError) else "inference_error"
            message = exc.message if isinstance(exc, MieError) else str(exc)
            error = {"error": {"code": code, "message": message}}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"
        finally:
            cancel.set()
            with registry_lock:
                registry.pop(generation_id, None)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Generation-ID": generation_id,
        },
    )


@router.delete("/stream/{generation_id}", status_code=status.HTTP_202_ACCEPTED)
def cancel_stream(generation_id: str, request: Request) -> dict[str, str | bool]:
    registry = request.app.state.inference_cancellations
    registry_lock = request.app.state.inference_cancellations_lock
    with registry_lock:
        cancel = registry.get(generation_id)
    if cancel is None:
        raise HTTPException(status_code=404, detail="generation is no longer active")
    cancel.set()
    return {"generation_id": generation_id, "cancelled": True}
