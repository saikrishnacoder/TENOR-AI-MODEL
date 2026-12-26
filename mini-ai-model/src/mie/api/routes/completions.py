"""Stateless, non-streaming chat used by the Django inference client."""

from __future__ import annotations

import sqlite3
import time
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mie.inference.types import GenerationOptions
from mie.models.release import REVIEWED_MODELS

router = APIRouter(prefix="/v1", tags=["chat"])
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"


@router.get("/models")
def ready_models(request: Request) -> dict:
    """Report only the reviewed model currently able to serve a prompt."""
    try:
        request.app.state.inference_budget.check()
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="Inference is temporarily unavailable") from exc
    loaded = request.app.state.manager.loaded_model
    model_id = loaded.model_id if loaded else None
    data = []
    if model_id in REVIEWED_MODELS and request.app.state.engine.is_model_ready(model_id):
        data.append({"id": model_id, "object": "model", "owned_by": "mini"})
    return {"object": "list", "data": data}


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1, max_length=128)
    messages: list[Message] = Field(min_length=1, max_length=128)
    stream: Literal[False] = False
    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)
    stop: str | list[str] | None = None

    @model_validator(mode="after")
    def validate_limits(self) -> ChatRequest:
        if sum(len(m.content) for m in self.messages) > 100_000:
            raise ValueError("Conversation exceeds 100,000 characters")
        if isinstance(self.stop, list) and len(self.stop) > 8:
            raise ValueError("At most eight stop sequences are supported")
        return self


@router.post("/chat/completions")
def complete(body: ChatRequest, request: Request) -> dict:
    if body.model not in REVIEWED_MODELS:
        raise HTTPException(status_code=403, detail="Use an approved Mini model ID")
    options = GenerationOptions(
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
        stop=[body.stop] if isinstance(body.stop, str) else body.stop or [],
    )
    result = request.app.state.engine.generate(
        [message.model_dump() for message in body.messages], options, model_id=body.model
    )
    stats = result.stats
    return {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result.model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": stats.prompt_tokens or 0,
            "completion_tokens": stats.completion_tokens or 0,
            "total_tokens": stats.total_tokens or 0,
        },
    }
