from __future__ import annotations

from celery import shared_task
from django.db import transaction
from django.utils import timezone

from inference.base import InferenceError
from .models import Run, Step
from .services import RunEngine, emit


def _process_run(run_id: int, *, resume: bool) -> dict:
    run = Run.objects.get(pk=run_id)
    try:
        engine = RunEngine(run)
        result = engine.resume() if resume else engine.start()
    except InferenceError:
        message = "The model service is unavailable. Try again when Mini is online."
        now = timezone.now()
        with transaction.atomic():
            run.status, run.error, run.finished_at = Run.Status.FAILED, message, now
            run.save(update_fields=("status", "error", "finished_at", "updated_at"))
            run.steps.filter(status=Step.Status.RUNNING).update(
                status=Step.Status.FAILED, output=message, finished_at=now, updated_at=now,
            )
            emit(run, "run_failed", code="inference_unavailable", error=message)
        return {"run_id": run_id, "status": run.status, "error": message}
    return {"run_id": run_id, "status": result.status, "error": result.error}


@shared_task(bind=True, max_retries=0)
def execute_run_task(self, run_id: int) -> dict:  # noqa: ARG001
    return _process_run(run_id, resume=False)


@shared_task(bind=True, max_retries=0)
def resume_run_task(self, run_id: int) -> dict:  # noqa: ARG001
    return _process_run(run_id, resume=True)
