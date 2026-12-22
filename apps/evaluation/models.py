from __future__ import annotations

from django.conf import settings
from django.db import models

from apps.core.models import TimeStampedModel


class EvalSuite(TimeStampedModel):
    name = models.CharField(max_length=150, unique=True)
    description = models.TextField(blank=True)
    is_regression_gate = models.BooleanField(default=False, help_text="Failures block promoting a new model version")

    class Meta:
        ordering = ("name",)

    def __str__(self) -> str:
        return self.name


class EvalCase(TimeStampedModel):
    suite = models.ForeignKey(EvalSuite, on_delete=models.CASCADE, related_name="cases")
    name = models.CharField(max_length=150)
    prompt = models.TextField(help_text="Instruction sent to the model")
    expected_contains = models.TextField(blank=True, help_text="Case-insensitive substrings, one per line")
    expect_citation = models.BooleanField(default=False, help_text="Answer must cite [n] from the knowledge base")
    max_latency_ms = models.PositiveIntegerField(default=0, help_text="0 disables the latency check")

    class Meta:
        ordering = ("suite", "id")

    def __str__(self) -> str:
        return f"{self.suite.name}/{self.name}"

    @property
    def expected_terms(self) -> list[str]:
        return [line.strip().lower() for line in self.expected_contains.splitlines() if line.strip()]


class EvalRun(TimeStampedModel):
    class Status(models.TextChoices):
        RUNNING = "running", "Running"
        SUCCEEDED = "succeeded", "Succeeded"
        FAILED = "failed", "Failed"

    suite = models.ForeignKey(EvalSuite, on_delete=models.CASCADE, related_name="runs")
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.RUNNING)
    backend = models.CharField(max_length=32, blank=True)
    model = models.CharField(max_length=200, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    started_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return f"{self.suite.name} {self.created_at:%Y-%m-%d %H:%M}"


class EvalResult(TimeStampedModel):
    run = models.ForeignKey(EvalRun, on_delete=models.CASCADE, related_name="results")
    case = models.ForeignKey(EvalCase, on_delete=models.CASCADE)
    passed = models.BooleanField(default=False)
    output = models.TextField(blank=True)
    latency_ms = models.PositiveIntegerField(default=0)
    tokens = models.PositiveIntegerField(default=0)
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ("id",)

    def __str__(self) -> str:
        return f"{self.case.name}: {'pass' if self.passed else 'fail'}"


class Feedback(TimeStampedModel):
    """Human feedback. Only explicitly approved feedback may become training data."""

    run = models.ForeignKey("agents.Run", on_delete=models.CASCADE, related_name="feedback")
    rating = models.PositiveSmallIntegerField(default=5)
    comment = models.TextField(blank=True)
    created_by = models.ForeignKey("auth.User", null=True, blank=True, on_delete=models.SET_NULL)
    approved_for_training = models.BooleanField(default=False)
    consent_note = models.CharField(max_length=255, blank=True)

    class Meta:
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return f"Feedback {self.rating}/5 on run {self.run_id}"
