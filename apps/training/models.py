from __future__ import annotations

from django.conf import settings
from django.db import models

from apps.core.models import TimeStampedModel


class Dataset(TimeStampedModel):
    """An instruction-tuning dataset, stored as rows plus an exported JSONL."""

    class Status(models.TextChoices):
        DRAFT = "draft", "Draft"
        READY = "ready", "Ready"
        ARCHIVED = "archived", "Archived"

    name = models.CharField(max_length=150, unique=True)
    description = models.TextField(blank=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.DRAFT)
    stats = models.JSONField(default=dict, blank=True)
    jsonl_path = models.CharField(max_length=500, blank=True)
    source = models.CharField(max_length=500, blank=True)
    license = models.CharField(max_length=160, blank=True)
    rights_confirmed_at = models.DateTimeField(null=True, blank=True, editable=False)
    rights_confirmed_by = models.ForeignKey(
        "auth.User", null=True, on_delete=models.SET_NULL, related_name="+", editable=False
    )
    rights_digest = models.CharField(max_length=64, blank=True, editable=False)
    created_by = models.ForeignKey("auth.User", null=True, blank=True, on_delete=models.SET_NULL)

    class Meta:
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return self.name

    @property
    def content_sha256(self) -> str:
        from .services import training_content

        return training_content(self)[1]


class DatasetRecord(TimeStampedModel):
    class Split(models.TextChoices):
        TRAIN = "train", "Train"
        VALIDATION = "validation", "Validation"

    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name="records")
    split = models.CharField(max_length=12, choices=Split.choices, default=Split.TRAIN)
    instruction = models.TextField()
    input = models.TextField(blank=True)
    output = models.TextField()
    tokens = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ("id",)
        indexes = [models.Index(fields=["dataset", "split"])]

    def __str__(self) -> str:
        return f"{self.dataset.name}: {self.instruction[:50]}"

    def as_text(self) -> str:
        parts = [f"### Instruction:\n{self.instruction.strip()}"]
        if self.input.strip():
            parts.append(f"### Input:\n{self.input.strip()}")
        parts.append(f"### Response:\n{self.output.strip()}")
        return "\n\n".join(parts)


class TrainingJob(TimeStampedModel):
    class Method(models.TextChoices):
        LORA = "lora", "LoRA"
        QLORA = "qlora", "QLoRA (4-bit, GPU)"
        FULL = "full", "Full fine-tune"
        TINY_FROM_SCRATCH = "tiny_from_scratch", "Train small LM from scratch"
        DRY_RUN = "dry_run", "Config validation only"

    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        RUNNING = "running", "Running"
        SUCCEEDED = "succeeded", "Succeeded"
        FAILED = "failed", "Failed"
        CANCELLED = "cancelled", "Cancelled"

    name = models.CharField(max_length=150)
    base_model = models.ForeignKey("registry.ModelArtifact", null=True, blank=True, on_delete=models.SET_NULL)
    base_model_name = models.CharField(max_length=200, help_text="HF repo id or local path")
    dataset = models.ForeignKey(Dataset, on_delete=models.PROTECT, related_name="jobs")
    method = models.CharField(max_length=24, choices=Method.choices, default=Method.LORA)
    hyperparameters = models.JSONField(default=dict, blank=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.QUEUED, db_index=True)
    metrics = models.JSONField(default=dict, blank=True)
    output_dir = models.CharField(max_length=500, blank=True)
    log = models.TextField(blank=True)
    error = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    created_by = models.ForeignKey("auth.User", null=True, blank=True, on_delete=models.SET_NULL)

    class Meta:
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return f"{self.name} ({self.method})"

    def output_path(self):
        from pathlib import Path

        return Path(settings.AI_WORKSPACE_ROOT).parent / "training" / f"job-{self.pk}"
