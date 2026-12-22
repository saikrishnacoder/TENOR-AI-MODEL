"""Memory routes: owner-scoped persistent memory CRUD, retrieval and settings.

Every route takes an explicit ``owner_id``. Another owner's memory answers 404,
identical to a missing one. Retrieval returns only stored memories with their
scores and explanations; an unmatched query returns ``found: false`` and no
hits.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from mie.memory.schemas import (
    MAX_MEMORY_CHARS,
    MemoryCategory,
    MemorySource,
    validate_owner_id,
    validate_session_id,
)
from mie.memory.store import UNSET

router = APIRouter(prefix="/api/v1/memory", tags=["memory"])


class OwnerBody(BaseModel):
    owner_id: str

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)


class MemoryCreate(OwnerBody):
    content: str = Field(min_length=1, max_length=MAX_MEMORY_CHARS)
    category: MemoryCategory = "long_term"
    session_id: str | None = None
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    source: MemorySource = "user"
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    expires_at: datetime | None = None
    pinned: bool = False

    @field_validator("session_id")
    @classmethod
    def _session(cls, value: str | None) -> str | None:
        return validate_session_id(value)


class MemoryPatch(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=MAX_MEMORY_CHARS)
    category: MemoryCategory | None = None
    session_id: str | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    source: MemorySource | None = None
    tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    expires_at: datetime | None = None
    pinned: bool | None = None

    @field_validator("session_id")
    @classmethod
    def _session(cls, value: str | None) -> str | None:
        return validate_session_id(value)


class RetrieveRequest(OwnerBody):
    query: str = Field(default="", max_length=2_000)
    session_id: str | None = None
    categories: list[MemoryCategory] | None = None
    tags: list[str] | None = None
    limit: int = Field(default=10, ge=1, le=100)
    min_score: float = Field(default=0.01, ge=0.0, le=1.0)

    @field_validator("session_id")
    @classmethod
    def _session(cls, value: str | None) -> str | None:
        return validate_session_id(value)


class ForgetManyRequest(OwnerBody):
    category: MemoryCategory | None = None
    session_id: str | None = None
    tag: str | None = None
    expired_only: bool = False

    @field_validator("session_id")
    @classmethod
    def _session(cls, value: str | None) -> str | None:
        return validate_session_id(value)


class SettingsUpdate(OwnerBody):
    enabled: bool | None = None
    disabled_categories: list[MemoryCategory] | None = None
    short_term_ttl_hours: float | None = Field(default=None, gt=0.0)
    long_term_ttl_hours: float | None = Field(default=None, gt=0.0)
    preference_ttl_hours: float | None = Field(default=None, gt=0.0)
    project_ttl_hours: float | None = Field(default=None, gt=0.0)
    knowledge_ttl_hours: float | None = Field(default=None, gt=0.0)
    summary_ttl_hours: float | None = Field(default=None, gt=0.0)
    max_memories: int | None = Field(default=None, ge=1, le=1_000_000)
    summarise_sessions: bool | None = None


class SummaryRequest(OwnerBody):
    max_chars: int = Field(default=1_000, ge=50, le=20_000)
    persist: bool = True
    forget_sources: bool = False
    categories: list[MemoryCategory] | None = None


def _manager(request: Request):
    return request.app.state.memory


def _unprocessable(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@router.post("/memories", status_code=201)
def create_memory(body: MemoryCreate, request: Request):
    try:
        record = _manager(request).remember(
            body.owner_id,
            body.content,
            category=body.category,
            session_id=body.session_id,
            importance=body.importance,
            source=body.source,
            tags=body.tags,
            metadata=body.metadata,
            expires_at=body.expires_at,
            pinned=body.pinned,
        )
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    return record.model_dump(mode="json")


@router.get("/memories")
def list_memories(
    request: Request,
    owner_id: str,
    category: MemoryCategory | None = None,
    session_id: str | None = None,
    tag: str | None = None,
    include_expired: bool = False,
    limit: int = 100,
    offset: int = 0,
):
    try:
        owner = validate_owner_id(owner_id)
        selected_session = validate_session_id(session_id) if session_id is not None else None
        records = _manager(request).list_memories(
            owner,
            category=category,
            session_id=selected_session if selected_session is not None else UNSET,
            tag=tag,
            include_expired=include_expired,
            limit=max(1, min(limit, 500)),
            offset=max(0, offset),
        )
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    return {"memories": [r.model_dump(mode="json") for r in records], "count": len(records)}


@router.post("/memories/retrieve")
def retrieve_memories(body: RetrieveRequest, request: Request):
    try:
        result = _manager(request).retrieve(
            body.owner_id,
            body.query,
            session_id=body.session_id,
            categories=list(body.categories) if body.categories is not None else None,
            tags=body.tags,
            limit=body.limit,
            min_score=body.min_score,
        )
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    payload = result.model_dump(mode="json")
    payload["context_text"] = result.context_text()
    return payload


@router.post("/memories/forget")
def forget_memories(body: ForgetManyRequest, request: Request):
    try:
        deleted = _manager(request).forget_many(
            body.owner_id,
            category=body.category,
            session_id=body.session_id if body.session_id is not None else UNSET,
            tag=body.tag,
            expired_only=body.expired_only,
        )
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    return {"deleted": deleted}


@router.post("/memories/expire")
def expire_memories(body: OwnerBody, request: Request):
    try:
        purged = _manager(request).expire(body.owner_id)
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    return {"purged": purged}


@router.get("/memories/{memory_id}")
def get_memory(memory_id: str, request: Request, owner_id: str):
    try:
        record = _manager(request).get(validate_owner_id(owner_id), memory_id)
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    return record.model_dump(mode="json")


@router.patch("/memories/{memory_id}")
def update_memory(memory_id: str, body: MemoryPatch, request: Request, owner_id: str):
    fields = body.model_dump(exclude_unset=True)
    try:
        record = _manager(request).update(validate_owner_id(owner_id), memory_id, **fields)
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    return record.model_dump(mode="json")


@router.delete("/memories/{memory_id}", status_code=204)
def delete_memory(memory_id: str, request: Request, owner_id: str) -> None:
    try:
        _manager(request).forget(validate_owner_id(owner_id), memory_id)
    except ValueError as exc:
        raise _unprocessable(exc) from exc


@router.get("/settings")
def get_settings_route(request: Request, owner_id: str):
    try:
        return _manager(request).settings(owner_id).model_dump(mode="json")
    except ValueError as exc:
        raise _unprocessable(exc) from exc


@router.put("/settings")
def update_settings_route(body: SettingsUpdate, request: Request):
    changes = body.model_dump(exclude_unset=True, exclude={"owner_id"})
    try:
        settings = _manager(request).update_settings(body.owner_id, **changes)
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    return settings.model_dump(mode="json")


@router.post("/sessions/{session_id}/summary")
def summarise_session_route(session_id: str, body: SummaryRequest, request: Request):
    try:
        result = _manager(request).summarise_session(
            body.owner_id,
            session_id,
            max_chars=body.max_chars,
            persist=body.persist,
            forget_sources=body.forget_sources,
            categories=list(body.categories) if body.categories is not None else None,
        )
    except ValueError as exc:
        raise _unprocessable(exc) from exc
    return result.model_dump(mode="json")


@router.get("/stats")
def memory_stats(request: Request, owner_id: str):
    try:
        return _manager(request).stats(owner_id).model_dump(mode="json")
    except ValueError as exc:
        raise _unprocessable(exc) from exc
