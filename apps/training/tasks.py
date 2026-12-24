from __future__ import annotations

import json
import subprocess

from celery import shared_task
from django.conf import settings
from django.utils import timezone

from .models import TrainingJob
from .services import build_training_plan, mark_finished, reviewed_training_data


@shared_task(bind=True, max_retries=0)
def run_training_job(self, job_id: int) -> dict:  # noqa: ARG001
    job = TrainingJob.objects.get(pk=job_id)
    job.status = TrainingJob.Status.RUNNING
    job.started_at = timezone.now()
    job.save(update_fields=("status", "started_at", "updated_at"))

    try:
        content = reviewed_training_data(job)
    except ValueError as exc:
        mark_finished(job, ok=False, error=str(exc))
        return {"status": job.status}
    plan = build_training_plan(job)
    job.hyperparameters = plan["parameters"]
    job.save(update_fields=("hyperparameters", "updated_at"))

    if job.method == TrainingJob.Method.DRY_RUN:
        records = job.dataset.records.count()
        if records == 0:
            mark_finished(job, ok=False, error="dataset has no records; import data first")
            return {"status": job.status}
        mark_finished(job, ok=True, metrics={"validated_records": records}, log=json.dumps(plan, indent=2))
        return {"status": job.status}

    output_dir = job.output_path()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        if content is not None:
            (output_dir / "train.jsonl").write_bytes(content)
        completed = subprocess.run(
            plan["command"],
            cwd=str(settings.BASE_DIR),
            capture_output=True,
            text=True,
            timeout=int(getattr(settings, "AI_TRAINING_TIMEOUT", 7200)),
        )
    except subprocess.TimeoutExpired:
        mark_finished(job, ok=False, error="training timed out")
        return {"status": job.status}
    except OSError as exc:
        mark_finished(job, ok=False, error=f"could not start training process: {exc}")
        return {"status": job.status}
    finally:
        if content is not None:
            (output_dir / "train.jsonl").unlink(missing_ok=True)

    log = (completed.stdout or "")[-30_000:] + (("\n[stderr]\n" + completed.stderr[-10_000:]) if completed.stderr else "")
    metrics_path = output_dir / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metrics = {}
    ok = completed.returncode == 0
    mark_finished(
        job,
        ok=ok,
        metrics=metrics,
        log=log,
        error="" if ok else f"training exited {completed.returncode}",
    )
    return {"status": job.status, "metrics": metrics}
