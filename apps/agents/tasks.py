from __future__ import annotations

from celery import shared_task

from .models import Run
from .services import RunEngine


@shared_task(bind=True, max_retries=0)
def execute_run_task(self, run_id: int) -> dict:  # noqa: ARG001
    run = Run.objects.get(pk=run_id)
    result = RunEngine(run).start()
    return {"run_id": run_id, "status": result.status, "error": result.error}


@shared_task(bind=True, max_retries=0)
def resume_run_task(self, run_id: int) -> dict:  # noqa: ARG001
    run = Run.objects.get(pk=run_id)
    result = RunEngine(run).resume()
    return {"run_id": run_id, "status": result.status, "error": result.error}
