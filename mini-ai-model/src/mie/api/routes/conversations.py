"""Conversation routes: owner-scoped sessions, history, context and chat.

Every route takes an explicit ``owner_id``; there is no ambient user in a local
API, so the owner is the isolation key and it is mandatory. Requests that omit
it, or a session id that belongs to another owner, get a 404 or a 422 — never
another owner's data.
"""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from mie.context.schemas import (
    MAX_MESSAGE_CHARS,
    MAX_SYSTEM_INSTRUCTIONS,
    STRATEGIES,
    validate_owner_id,
)

router = APIRouter(prefix="/api/v1/conversations", tags=["conversations"])


class SessionCreate(BaseModel):
    owner_id: str
    title: str | None = Field(default=None, max_length=200)
    system_instructions: str | None = Field(default=None, max_length=MAX_SYSTEM_INSTRUCTIONS)
    strategy: str | None = None
    max_context_tokens: int | None = Field(default=None, ge=128, le=1_048_576)
    reserved_output_tokens: int | None = Field(default=None, ge=0, le=1_048_576)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("strategy")
    @classmethod
    def _strategy(cls, value: str | None) -> str | None:
        if value is not None and value not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        return value


class SessionPatch(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    system_instructions: str | None = Field(default=None, max_length=MAX_SYSTEM_INSTRUCTIONS)
    strategy: str | None = None
    max_context_tokens: int | None = Field(default=None, ge=128, le=1_048_576)
    reserved_output_tokens: int | None = Field(default=None, ge=0, le=1_048_576)

    @field_validator("strategy")
    @classmethod
    def _strategy(cls, value: str | None) -> str | None:
        if value is not None and value not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        return value


class OwnerBody(BaseModel):
    owner_id: str

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)


class TurnRequest(OwnerBody):
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    role: Literal["user", "assistant"] = "user"


class ContextRequest(OwnerBody):
    prompt: str | None = Field(default=None, max_length=MAX_MESSAGE_CHARS)


def _manager(request: Request):
    return request.app.state.conversations


def _sessions(request: Request):
    return request.app.state.sessions


@router.post("/sessions", status_code=201)
def create_session(body: SessionCreate, request: Request):
    session = _sessions(request).create_session(
        body.owner_id,
        title=body.title,
        system_instructions=body.system_instructions,
        strategy=body.strategy,
        max_context_tokens=body.max_context_tokens,
        reserved_output_tokens=body.reserved_output_tokens,
    )
    return session.model_dump(mode="json")


@router.get("/sessions")
def list_sessions(request: Request, owner_id: str, limit: int = 50, offset: int = 0):
    sessions = _sessions(request).list_sessions(
        owner_id, limit=max(1, min(limit, 200)), offset=max(0, offset)
    )
    return {"sessions": [s.model_dump(mode="json") for s in sessions], "count": len(sessions)}


@router.get("/sessions/{session_id}")
def get_session(session_id: str, request: Request, owner_id: str):
    return _sessions(request).get_session(session_id, owner_id).model_dump(mode="json")


@router.patch("/sessions/{session_id}")
def update_session(session_id: str, body: SessionPatch, request: Request, owner_id: str):
    fields = body.model_dump(exclude_unset=True)
    session = _sessions(request).update_session(session_id, owner_id, **fields)
    return session.model_dump(mode="json")


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, request: Request, owner_id: str) -> None:
    _sessions(request).delete_session(session_id, owner_id)


@router.post("/sessions/{session_id}/reset")
def reset_session(session_id: str, body: OwnerBody, request: Request):
    session = _manager(request).reset(session_id, body.owner_id)
    return session.model_dump(mode="json")


@router.get("/sessions/{session_id}/messages")
def list_messages(session_id: str, request: Request, owner_id: str, limit: int = 100):
    messages = _manager(request).history(session_id, owner_id, limit=max(1, min(limit, 1000)))
    return {"messages": [m.model_dump(mode="json") for m in messages], "count": len(messages)}


@router.post("/sessions/{session_id}/messages")
def add_message(session_id: str, body: TurnRequest, request: Request):
    manager = _manager(request)
    if body.role == "assistant":
        message = manager.add_assistant_message(session_id, body.owner_id, body.content)
    else:
        message = manager.add_user_message(session_id, body.owner_id, body.content)
    return message.model_dump(mode="json")


@router.post("/sessions/{session_id}/context")
def build_context(session_id: str, body: ContextRequest, request: Request):
    manager = _manager(request)
    manager.refresh_token_counter()
    window = manager.build_context(session_id, body.owner_id, prompt=body.prompt)
    return window.model_dump(mode="json")


@router.post("/sessions/{session_id}/chat")
def chat(session_id: str, body: TurnRequest, request: Request):
    result = _manager(request).send(session_id, body.owner_id, body.content)
    return result.model_dump(mode="json")


@router.post("/sessions/{session_id}/stream")
def chat_stream(session_id: str, body: TurnRequest, request: Request):
    manager = _manager(request)

    def events():
        for chunk in manager.stream(session_id, body.owner_id, body.content):
            if chunk.done and chunk.result is not None:
                payload = {
                    "done": True,
                    "session_id": chunk.result.session_id,
                    "reply": chunk.result.reply.model_dump(mode="json"),
                }
            else:
                payload = {"delta": chunk.delta}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
