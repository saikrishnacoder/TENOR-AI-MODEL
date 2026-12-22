"""Dataset preparation and training orchestration.

Dataset prep is deterministic data engineering: parse, clean, deduplicate,
split, export. Training itself shells out to scripts/train_lora.py (PEFT on a
pretrained model) or scripts/train_tiny_lm.py (a small model trained from
scratch), so the heavy ML dependencies never load inside the web process.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.utils import timezone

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


def import_jsonl(dataset: Dataset, raw: str, *, validation_ratio: float = 0.1) -> PrepReport:
    """Parse JSONL text into DatasetRecord rows with dedupe and a split."""
    accepted: list[dict] = []
    rejected = duplicates = 0
    seen: set[str] = set()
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
        fingerprint = (record["instruction"] + "\x1f" + record["output"])[:4000]
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)
        accepted.append(record)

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
    dataset.jsonl_path = export_jsonl(dataset)
    dataset.save(update_fields=("stats", "status", "jsonl_path", "updated_at"))
    return PrepReport(len(accepted), rejected, duplicates, train_count, validation_count)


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
        "--dataset", str(Path(settings.BASE_DIR) / "data" / "datasets" / f"dataset-{job.dataset_id}" / "train.jsonl"),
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
