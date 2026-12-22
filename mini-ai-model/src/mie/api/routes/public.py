"""Stable public REST surface for local applications.

These routes expose the core MIE capabilities under short, documented paths.
Each one delegates to the same handler as the feature-specific route, so
validation, owner isolation and error mapping are shared. Nothing here exposes
filesystem browsing, shell execution, training, evaluation or model deletion.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict, Field

from mie.api.routes import inference as inference_routes
from mie.api.routes import knowledge as knowledge_routes
from mie.api.routes import memory as memory_routes
from mie.api.routes import models as model_routes
from mie.api.routes import system as system_routes
from mie.api.routes.memory import MemoryCreate
from mie.inference.types import GenerationRequest, GenerationResponse
from mie.knowledge.schemas import AskRequest, RAGAnswer
from mie.models.schemas import HealthResponse, LoadResponse

router = APIRouter(prefix="/api/v1", tags=["MIE API"])
health_router = APIRouter(tags=["system"])


class ModelActionRequest(BaseModel):
    """Body for the canonical model load and unload routes."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1, max_length=128)


class PublicMemoryCreate(MemoryCreate):
    """Memory create body for the canonical route; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


@health_router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness and readiness",
    description="Lightweight health probe for the local service; needs no API token.",
)
def root_health(request: Request) -> HealthResponse:
    return system_routes.health(request)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Versioned health and readiness",
    description="Same payload as GET /health, under the versioned API prefix.",
)
def api_health(request: Request) -> HealthResponse:
    return system_routes.health(request)


@router.post(
    "/models/load",
    response_model=LoadResponse,
    summary="Load an installed model",
    description=(
        "Loads an installed model into memory so it can serve generation. "
        "The model must already be installed; nothing is downloaded here."
    ),
)
def load_model(body: ModelActionRequest, request: Request) -> LoadResponse:
    return model_routes.load_model(body.model_id, request)


@router.post(
    "/models/unload",
    response_model=LoadResponse,
    summary="Unload the loaded model",
    description="Releases the loaded model and its memory.",
)
def unload_model(body: ModelActionRequest, request: Request) -> LoadResponse:
    return model_routes.unload_model(body.model_id, request)


@router.post(
    "/generate",
    response_model=GenerationResponse,
    summary="Generate a complete response",
    description="Runs local inference and returns the full text with timing statistics.",
)
def generate(body: GenerationRequest, request: Request) -> GenerationResponse:
    return inference_routes.complete(body, request)


@router.post(
    "/generate/stream",
    summary="Stream a response as server-sent events",
    description=(
        "Streams token chunks as SSE `data:` lines and ends with `data: [DONE]`. "
        "Failures arrive as an `event: error` message."
    ),
)
def generate_stream(body: GenerationRequest, request: Request) -> Any:
    return inference_routes.stream(body, request)


@router.post(
    "/memory",
    status_code=status.HTTP_201_CREATED,
    summary="Store one owner-scoped memory",
    description="Creates a persistent memory for the given owner and returns the stored record.",
)
def create_memory(body: PublicMemoryCreate, request: Request) -> Any:
    return memory_routes.create_memory(body, request)


@router.post(
    "/knowledge/query",
    response_model=RAGAnswer,
    summary="Answer a question from the owner's documents",
    description=(
        "Retrieves passages from the owner's indexed documents and returns them with "
        "source attributions. With generate=true and a loaded model, a grounded answer "
        "is also produced and labelled separately from the retrieved facts."
    ),
)
def knowledge_query(body: AskRequest, request: Request) -> RAGAnswer:
    return knowledge_routes.ask(body, request)
