"""Dataset preparation and training orchestration.

Dataset prep is deterministic data engineering: parse, clean, deduplicate,
split, export. Training itself shells out to scripts/train_lora.py (PEFT on a
pretrained model) or scripts/train_tiny_lm.py (a small model trained from
scratch), so the heavy ML dependencies never load inside the web process.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.utils import timezone

from apps.core.model_policy import policy_enabled, training_errors

from .models import Dataset, DatasetRecord, TrainingJob

MAX_RECORD_CHARS = 8000
MIN_RECORD_CHARS = 8


@dataclass
class PrepReport:
    accepted: int
    rejected: int
    duplicates: int
    train: int
    validation: int


def _clean(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def normalise_record(row: dict) -> dict | None:
    """Accept the common SFT shapes and return {instruction,input,output}."""
    instruction = row.get("instruction") or row.get("prompt") or row.get("question") or row.get("messages")
    output = row.get("output") or row.get("response") or row.get("completion") or row.get("answer")
    if isinstance(row.get("messages"), list) and row["messages"]:
        turns = row["messages"]
        if not all(isinstance(turn, dict) for turn in turns):
            return None
        user_turns = [t for t in turns if str(t.get("role")) == "user"]
        assistant_turns = [t for t in turns if str(t.get("role")) == "assistant"]
        if user_turns and assistant_turns:
            instruction = user_turns[0].get("content", "")
            output = assistant_turns[-1].get("content", "")
    if not isinstance(instruction, str) or not isinstance(output, str):
        return None
    instruction, output = _clean(instruction), _clean(output)
    if len(instruction) < MIN_RECORD_CHARS or len(output) < MIN_RECORD_CHARS:
        return None
    if len(instruction) > MAX_RECORD_CHARS or len(output) > MAX_RECORD_CHARS:
        return None
    return {"instruction": instruction, "input": _clean(str(row.get("input", ""))), "output": output}


@transaction.atomic
def import_jsonl(dataset: Dataset, raw: str, *, validation_ratio: float = 0.1) -> PrepReport:
    """Parse JSONL text into DatasetRecord rows with dedupe and a split."""
    accepted: list[dict] = []
    rejected = duplicates = 0
    seen: set[tuple[str, str, str]] = set()
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            rejected += 1
            continue
        if not isinstance(row, dict):
            rejected += 1
            continue
        record = normalise_record(row)
        if record is None:
            rejected += 1
            continue
        fingerprint = (record["instruction"], record["input"], record["output"])
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)
        accepted.append(record)

    if not accepted:
        # A failed replacement must leave previous rows, exports and approval intact.
        return PrepReport(0, rejected, duplicates, 0, 0)
    Dataset.objects.select_for_update().get(pk=dataset.pk)
    dataset.records.all().delete()
    train_count = 0
    validation_count = 0
    stride = max(1, int(round(1 / validation_ratio))) if validation_ratio > 0 else 0
    rows = []
    for position, record in enumerate(accepted):
        split = DatasetRecord.Split.VALIDATION if stride and position % stride == stride - 1 else DatasetRecord.Split.TRAIN
        if split == DatasetRecord.Split.TRAIN:
            train_count += 1
        else:
            validation_count += 1
        text = "\n".join(filter(None, [record["instruction"], record["input"], record["output"]]))
        rows.append(
            DatasetRecord(
                dataset=dataset,
                split=split,
                instruction=record["instruction"],
                input=record["input"],
                output=record["output"],
                tokens=max(1, len(text) // 4),
            )
        )
    DatasetRecord.objects.bulk_create(rows, batch_size=500)

    dataset.stats = {
        "accepted": len(accepted),
        "rejected": rejected,
        "duplicates": duplicates,
        "train": train_count,
        "validation": validation_count,
    }
    dataset.status = Dataset.Status.READY if accepted else Dataset.Status.DRAFT
    dataset.jsonl_path = "" if settings.ON_VERCEL else export_jsonl(dataset)
    dataset.rights_confirmed_by = dataset.rights_confirmed_at = None
    dataset.rights_digest = ""
    dataset.save(update_fields=(
        "stats", "status", "jsonl_path", "updated_at",
        "rights_confirmed_at", "rights_confirmed_by", "rights_digest",
    ))
    return PrepReport(len(accepted), rejected, duplicates, train_count, validation_count)


def training_content(dataset: Dataset) -> tuple[bytes, str]:
    """Return the exact ordered rows that the worker can use for training."""
    rows = dataset.records.filter(split=DatasetRecord.Split.TRAIN).order_by("pk")
    content = b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode()
        for row in rows.values("instruction", "input", "output").iterator()
    )
    return content, hashlib.sha256(content).hexdigest()


@transaction.atomic
def set_rights(dataset: Dataset, user, *, confirmed: bool, content_sha256: str,
               source: str = "", license: str = "") -> Dataset:
    dataset = Dataset.objects.select_for_update().get(pk=dataset.pk)
    if not user.is_staff and dataset.created_by_id != user.pk:
        raise PermissionDenied("Only the dataset owner or a staff member can review permissions.")
    content, digest = training_content(dataset)
    if confirmed:
        if not content or digest != content_sha256:
            raise ValueError("Review the current training rows before confirming permission.")
        if not source.strip() or not license.strip() or len(source) > 500 or len(license) > 160:
            raise ValueError("Provide the dataset source and licence.")
        dataset.source, dataset.license = source.strip(), license.strip()
    dataset.rights_confirmed_at = timezone.now() if confirmed else None
    dataset.rights_confirmed_by = user if confirmed else None
    dataset.rights_digest = digest if confirmed else ""
    dataset.save(update_fields=(
        "source", "license", "rights_confirmed_at", "rights_confirmed_by", "rights_digest", "updated_at",
    ))
    return dataset


def reviewed_training_data(job: TrainingJob) -> bytes | None:
    if job.method == TrainingJob.Method.DRY_RUN:
        return None
    if settings.AI_LOCAL_ONLY:
        raise ValueError("Training runs only in Mini Studio on the model host.")
    if not policy_enabled():
        return None
    if settings.ON_VERCEL and settings.CELERY_TASK_ALWAYS_EAGER:
        raise ValueError("Configure an external training worker before running jobs on Vercel.")
    if job.method not in TrainingJob.Method.values:
        raise ValueError("Unknown training method.")
    base = None if job.method == TrainingJob.Method.TINY_FROM_SCRATCH else job.base_model_name
    errors = training_errors(base, job.hyperparameters)
    if errors:
        raise ValueError(" ".join(errors.values()))
    current = Dataset.objects.get(pk=job.dataset_id)
    content, digest = training_content(current)
    if not (content and current.rights_confirmed_at and current.rights_confirmed_by_id
            and current.source and current.license and current.rights_digest == digest):
        raise ValueError("Confirm training permission for the current dataset before starting.")
    return content


def export_jsonl(dataset: Dataset) -> str:
    """Write train/validation JSONL files and return the train path."""
    root = Path(settings.AI_WORKSPACE_ROOT).parent / "datasets" / f"dataset-{dataset.pk}"
    root.mkdir(parents=True, exist_ok=True)
    for split, filename in ((DatasetRecord.Split.TRAIN, "train.jsonl"), (DatasetRecord.Split.VALIDATION, "validation.jsonl")):
        path = root / filename
        with path.open("w", encoding="utf-8") as handle:
            for record in dataset.records.filter(split=split):
                handle.write(json.dumps({
                    "instruction": record.instruction,
                    "input": record.input,
                    "output": record.output,
                }, ensure_ascii=False) + "\n")
    return str(root / "train.jsonl")


def default_hyperparameters(method: str) -> dict:
    if method == TrainingJob.Method.QLORA:
        return {"epochs": 2, "learning_rate": 0.0002, "batch_size": 1, "grad_accum": 16, "max_length": 1024,
                "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "load_in_4bit": True}
    if method == TrainingJob.Method.FULL:
        return {"epochs": 1, "learning_rate": 0.00002, "batch_size": 1, "grad_accum": 8, "max_length": 512}
    if method == TrainingJob.Method.TINY_FROM_SCRATCH:
        return {"steps": 300, "learning_rate": 0.003, "block_size": 128, "n_layer": 2, "n_head": 4, "n_embd": 128}
    return {"epochs": 1, "learning_rate": 0.0002, "batch_size": 2, "grad_accum": 4, "max_length": 512,
            "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "load_in_4bit": False}


def build_training_plan(job: TrainingJob) -> dict:
    """The exact, inspectable plan a run would execute (shown in the UI too)."""
    params = {**default_hyperparameters(job.method), **(job.hyperparameters or {})}
    script = "scripts/train_tiny_lm.py" if job.method == TrainingJob.Method.TINY_FROM_SCRATCH else "scripts/train_lora.py"
    command = [
        settings.BASE_DIR / ".venv" / "Scripts" / "python.exe" if (settings.BASE_DIR / ".venv" / "Scripts" / "python.exe").exists() else "python",
        str(Path(settings.BASE_DIR) / script),
        "--dataset", str(job.output_path() / "train.jsonl" if policy_enabled() else
                         Path(settings.AI_WORKSPACE_ROOT).parent / "datasets" / f"dataset-{job.dataset_id}" / "train.jsonl"),
        "--output-dir", str(job.output_path()),
        "--method", job.method,
    ]
    if job.method not in {TrainingJob.Method.TINY_FROM_SCRATCH}:
        command += ["--base-model", job.base_model_name]
    for key, value in params.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            command.append(flag) if value else None
        else:
            command += [flag, str(value)]
    return {"script": script, "command": [str(part) for part in command], "parameters": params, "output_dir": str(job.output_path())}


def start_job(job: TrainingJob, *, launch: bool = True) -> TrainingJob:
    from .tasks import run_training_job

    reviewed_training_data(job)
    if job.pk is None:
        job.save()
    job.status = TrainingJob.Status.QUEUED
    job.output_dir = str(job.output_path())
    job.started_at = None
    job.error = ""
    job.log = ""
    job.save(update_fields=("status", "output_dir", "started_at", "error", "log", "updated_at"))
    if launch:
        if settings.CELERY_TASK_ALWAYS_EAGER:
            run_training_job(job.pk)
        else:
            run_training_job.delay(job.pk)
    return job


def dataset_sample_text(dataset: Dataset, limit: int = 50) -> str:
    return "\n".join(record.as_text() for record in dataset.records.order_by("?")[:limit])


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def mark_finished(job: TrainingJob, *, ok: bool, metrics: dict | None = None, log: str = "", error: str = "") -> None:
    job.status = TrainingJob.Status.SUCCEEDED if ok else TrainingJob.Status.FAILED
    job.metrics = metrics or job.metrics
    job.log = (job.log + "\n" + log)[-40_000:]
    job.error = error[:5000]
    job.finished_at = timezone.now()
    job.save(update_fields=("status", "metrics", "log", "error", "finished_at", "updated_at"))
