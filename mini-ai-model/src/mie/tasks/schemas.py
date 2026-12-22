"""Typed request, plan and record schemas for the task planner."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mie.knowledge.schemas import validate_owner_id

TaskState = Literal["queued", "running", "succeeded", "failed"]


class PlanStep(BaseModel):
    """One ordered step in a task plan, produced by the local model."""

    index: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=200)
    detail: str = Field(min_length=1, max_length=2000)
    tool: str | None = Field(default=None, max_length=128)


class TaskErrorDetail(BaseModel):
    code: str
    message: str


class TaskPlanRequest(BaseModel):
    """Input for ``POST /tasks/plan``; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    owner_id: str = Field(min_length=1, max_length=128)
    goal: str = Field(min_length=3, max_length=4000)
    context: str | None = Field(default=None, max_length=8000)
    model_id: str | None = Field(default=None, max_length=128)
    max_steps: int = Field(default=5, ge=1, le=20)
    max_tokens: int = Field(default=512, ge=64, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = Field(default=42, ge=-1)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("goal")
    @classmethod
    def _goal(cls, value: str) -> str:
        goal = value.strip()
        if len(goal) < 3:
            raise ValueError("goal must contain at least 3 non-whitespace characters")
        return goal


class TaskRecord(BaseModel):
    """Persisted state of one planning task, scoped to its owner."""

    task_id: str
    owner_id: str
    goal: str
    status: TaskState
    model_id: str | None = None
    max_steps: int = Field(ge=1)
    plan: list[PlanStep] | None = None
    error: TaskErrorDetail | None = None
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
