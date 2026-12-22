"""Inference data types shared by the engine, backends and the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FinishReason = Literal["stop", "length", "cancelled"]


class GenerationOptions(BaseModel):
    """Sampling and length controls for one generation request."""

    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    stop: list[str] = Field(default_factory=list, max_length=8)
    seed: int = Field(default=-1, ge=-1)


class TokenStats(BaseModel):
    """Timing and token accounting for one generation."""

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    duration_ms: float = Field(ge=0)
    time_to_first_token_ms: float | None = Field(default=None, ge=0)
    tokens_per_second: float | None = Field(default=None, ge=0)
    usage_source: str = "unknown"


class GenerationResult(BaseModel):
    model_id: str
    text: str
    finish_reason: FinishReason
    stats: TokenStats
    device: Literal["cpu", "cuda"] = "cpu"


class StreamChunk(BaseModel):
    delta: str = ""
    index: int = Field(default=0, ge=0)
    done: bool = False
    finish_reason: FinishReason | None = None
    stats: TokenStats | None = None


class InferenceStatus(BaseModel):
    backend: str
    backend_available: bool
    backend_reason: str | None = None
    supports_gpu_offload: bool = False
    loaded_model: str | None = None
    device: Literal["cpu", "cuda"] | None = None
    model_dir: str
    last_generation: TokenStats | None = None
    recent_generations: int = Field(default=0, ge=0)


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    system_prompt: str | None = Field(default=None, max_length=10_000)
    model_id: str | None = None
    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    stop: list[str] = Field(default_factory=list, max_length=8)
    seed: int = Field(default=-1, ge=-1)

    def options(self) -> GenerationOptions:
        return GenerationOptions(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            stop=self.stop,
            seed=self.seed,
        )


class GenerationResponse(BaseModel):
    model_id: str
    text: str
    finish_reason: FinishReason
    stats: TokenStats
    device: Literal["cpu", "cuda"] = "cpu"


class RuntimeLoadResponse(BaseModel):
    model_id: str
    state: str
    device: Literal["cpu", "cuda"]
    backend: str
    loader: str
    weights_in_memory: bool
    path: str
    size_bytes: int
    load_time_ms: float = Field(ge=0)
    memory: dict[str, float | int | str] = Field(default_factory=dict)
