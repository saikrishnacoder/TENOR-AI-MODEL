"""Task service: plans a goal with the loaded local model in a worker thread.

Nothing is queued unless a model is actually ready, and a plan is stored only
after the model's JSON output parses into validated steps. A generation that
fails or produces unusable output marks the task ``failed``; no plan is invented.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mie.config.settings import Settings
from mie.core.exceptions import (
    MieError,
    ModelNotLoadedError,
    TaskNotFoundError,
    TaskPlanError,
)
from mie.inference.engine import InferenceEngine
from mie.inference.types import GenerationOptions
from mie.tasks.schemas import PlanStep, TaskErrorDetail, TaskPlanRequest, TaskRecord
from mie.tasks.store import SQLiteTaskStore

logger = logging.getLogger("mie.tasks")

PLANNER_SYSTEM_PROMPT = (
    "You are a planning component. Break the user's goal into ordered, concrete steps. "
    "Reply with ONLY a JSON object of the form "
    '{"steps": [{"title": "short title", "detail": "what to do", "tool": null}]}. '
    "Use at most the requested number of steps. Do not wrap the JSON in prose."
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class _StepDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(min_length=1, max_length=200)
    detail: str = Field(min_length=1, max_length=2000)
    tool: str | None = Field(default=None, max_length=128)


class _PlanDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    steps: list[_StepDraft] = Field(min_length=1)


def parse_plan(raw_text: str, max_steps: int) -> list[PlanStep]:
    """Parse model output into ordered steps, raising TaskPlanError on bad JSON."""
    text = _FENCE_RE.sub("", raw_text.strip()).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise TaskPlanError("The model did not return a JSON plan object.")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise TaskPlanError(f"The model output was not valid JSON: {exc.msg}.") from exc
    try:
        draft = _PlanDraft.model_validate(payload)
    except ValidationError as exc:
        raise TaskPlanError(
            f"The plan JSON did not match the expected shape: {exc.error_count()} problem(s)."
        ) from exc
    steps: list[PlanStep] = []
    for number, item in enumerate(draft.steps[:max_steps], start=1):
        title = item.title.strip()
        detail = item.detail.strip()
        if not title or not detail:
            continue
        steps.append(
            PlanStep(
                index=number,
                title=title,
                detail=detail,
                tool=(item.tool.strip() or None) if item.tool else None,
            )
        )
    if not steps:
        raise TaskPlanError("The plan contained no usable steps.")
    return steps


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _build_prompt(request: TaskPlanRequest, max_steps: int) -> str:
    parts = [f"Goal: {request.goal}", f"Return at most {max_steps} step(s)."]
    if request.context:
        parts.append(f"Additional context:\n{request.context}")
    return "\n\n".join(parts)


class TaskService:
    """Create, run and read owner-scoped planning tasks."""

    def __init__(
        self,
        settings: Settings,
        engine: InferenceEngine,
        store: SQLiteTaskStore | None = None,
    ) -> None:
        self._settings = settings
        self._engine = engine
        self._store = store or SQLiteTaskStore(settings.tasks_database_path)
        self._store.initialize()
        self._store.recover_interrupted(updated_at=_utc_now())
        self._semaphore = threading.BoundedSemaphore(settings.tasks_max_concurrent)
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

    @property
    def store(self) -> SQLiteTaskStore:
        return self._store

    def submit(self, request: TaskPlanRequest) -> TaskRecord:
        status = self._engine.status()
        loaded = status.loaded_model
        if loaded is None:
            raise ModelNotLoadedError("Load a model before requesting a task plan.")
        if request.model_id and request.model_id != loaded:
            raise ModelNotLoadedError(
                f"Requested model {request.model_id!r} is not loaded; {loaded!r} is."
            )
        now = _utc_now()
        record = TaskRecord(
            task_id=f"task_{uuid4().hex[:16]}",
            owner_id=request.owner_id,
            goal=request.goal,
            status="queued",
            model_id=loaded,
            max_steps=min(request.max_steps, self._settings.tasks_max_steps),
            created_at=now,
            updated_at=now,
        )
        self._store.create(record)
        self._start(record, request)
        return record

    def get(self, owner_id: str, task_id: str) -> TaskRecord:
        record = self._store.get(owner_id, task_id)
        if record is None:
            raise TaskNotFoundError(f"No task {task_id!r} exists for this owner.")
        return record

    def wait_for_finish(self, task_id: str, timeout: float = 10.0) -> None:
        """Join the worker for ``task_id`` if it is running in this process."""
        with self._lock:
            thread = self._threads.get(task_id)
        if thread is not None:
            thread.join(timeout=timeout)

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=timeout)

    def _start(self, record: TaskRecord, request: TaskPlanRequest) -> None:
        thread = threading.Thread(
            target=self._run,
            args=(record.task_id, request, record.model_id or "", record.max_steps),
            name=f"mie-{record.task_id}",
            daemon=True,
        )
        with self._lock:
            self._threads[record.task_id] = thread
        thread.start()

    def _run(self, task_id: str, request: TaskPlanRequest, model_id: str, max_steps: int) -> None:
        try:
            with self._semaphore:
                self._store.mark_running(task_id, updated_at=_utc_now())
                try:
                    steps = self._plan(request, model_id, max_steps)
                except MieError as exc:
                    self._store.mark_failed(
                        task_id,
                        error=TaskErrorDetail(code=exc.code, message=exc.message),
                        updated_at=_utc_now(),
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    logger.exception("Task %s failed unexpectedly", task_id)
                    self._store.mark_failed(
                        task_id,
                        error=TaskErrorDetail(code="task_failed", message=str(exc)),
                        updated_at=_utc_now(),
                    )
                else:
                    self._store.mark_succeeded(
                        task_id, plan=steps, model_id=model_id, updated_at=_utc_now()
                    )
        finally:
            with self._lock:
                self._threads.pop(task_id, None)

    def _plan(self, request: TaskPlanRequest, model_id: str, max_steps: int) -> list[PlanStep]:
        result = self._engine.generate(
            _build_prompt(request, max_steps),
            GenerationOptions(
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                seed=request.seed,
            ),
            system_prompt=PLANNER_SYSTEM_PROMPT,
            model_id=model_id,
        )
        return parse_plan(result.text, max_steps)
