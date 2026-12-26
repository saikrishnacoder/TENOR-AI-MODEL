from __future__ import annotations

import hashlib
from pathlib import Path

from django.conf import settings
from django.db import models

from apps.core.models import TimeStampedModel


def run_workspace_path(run: "Run") -> str:
    root = Path(settings.AI_WORKSPACE_ROOT) / f"run-{run.pk}"
    return str(root)


class Agent(TimeStampedModel):
    """A specialised agent role with its own system prompt and tool set."""

    slug = models.SlugField(max_length=60, unique=True)
    name = models.CharField(max_length=120)
    role = models.CharField(max_length=120)
    system_prompt = models.TextField()
    allowed_tools = models.JSONField(default=list, blank=True, help_text="Tool names; empty means all safe tools")
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ("slug",)

    def __str__(self) -> str:
        return self.name

    @property
    def available_tools(self):
        from .tools import tool_enabled

        return [name for name in self.allowed_tools if tool_enabled(name)]


class Run(TimeStampedModel):
    """One autonomous execution of one objective."""

    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        PLANNING = "planning", "Planning"
        RUNNING = "running", "Running"
        AWAITING_APPROVAL = "awaiting_approval", "Awaiting approval"
        SUCCEEDED = "succeeded", "Succeeded"
        FAILED = "failed", "Failed"
        CANCELLED = "cancelled", "Cancelled"

    objective = models.TextField()
    status = models.CharField(max_length=24, choices=Status.choices, default=Status.QUEUED, db_index=True)
    created_by = models.ForeignKey("auth.User", null=True, blank=True, on_delete=models.SET_NULL, related_name="runs")
    backend = models.CharField(max_length=32, default="transformers")
    model = models.CharField(max_length=200, default="")
    plan = models.JSONField(default=list, blank=True)
    result = models.TextField(blank=True)
    error = models.TextField(blank=True)
    attempts = models.PositiveIntegerField(default=0)
    max_attempts = models.PositiveIntegerField(default=3)
    max_steps = models.PositiveIntegerField(default=12)
    prompt_tokens = models.PositiveIntegerField(default=0)
    completion_tokens = models.PositiveIntegerField(default=0)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return f"Run#{self.pk} {self.objective[:60]}"

    def workspace_path(self) -> Path:
        return Path(run_workspace_path(self))

    @property
    def workspace(self) -> str:
        return run_workspace_path(self)

    def record_event(self, event_type: str, **payload) -> "RunEvent":
        return RunEvent.objects.create(run=self, event_type=event_type, payload=payload)


class Step(TimeStampedModel):
    """One planned subtask and its execution record."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        DONE = "done", "Done"
        FAILED = "failed", "Failed"
        SKIPPED = "skipped", "Skipped"

    run = models.ForeignKey(Run, on_delete=models.CASCADE, related_name="steps")
    index = models.PositiveIntegerField()
    title = models.CharField(max_length=255)
    agent_slug = models.CharField(max_length=60, default="orchestrator")
    tool = models.CharField(max_length=40, blank=True, help_text="Preferred tool for this step")
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    input = models.TextField(blank=True)
    output = models.TextField(blank=True)
    acceptance = models.TextField(blank=True, help_text="How the critic verifies this step")
    retries = models.PositiveIntegerField(default=0)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ("run", "index")
        unique_together = ("run", "index")

    def __str__(self) -> str:
        return f"Run#{self.run_id} step {self.index}: {self.title}"


class ToolCall(TimeStampedModel):
    """Every tool invocation with arguments, result and policy decision."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        APPROVED = "approved", "Approved"
        REJECTED = "rejected", "Rejected"
        RUNNING = "running", "Running"
        SUCCEEDED = "succeeded", "Succeeded"
        FAILED = "failed", "Failed"

    step = models.ForeignKey(Step, on_delete=models.CASCADE, related_name="tool_calls")
    tool = models.CharField(max_length=40, db_index=True)
    args = models.JSONField(default=dict)
    result = models.TextField(blank=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    error = models.TextField(blank=True)
    duration_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("id",)

    def __str__(self) -> str:
        return f"{self.tool} ({self.status})"


class Approval(TimeStampedModel):
    """Human-in-the-loop gate for sensitive operations."""

    class Action(models.TextChoices):
        APPROVE = "approve", "Approve"
        REJECT = "reject", "Reject"

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        APPROVED = "approved", "Approved"
        REJECTED = "rejected", "Rejected"

    run = models.ForeignKey(Run, on_delete=models.CASCADE, related_name="approvals")
    tool_call = models.ForeignKey(ToolCall, null=True, blank=True, on_delete=models.CASCADE, related_name="approvals")
    reason = models.TextField()
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING, db_index=True)
    decided_by = models.ForeignKey("auth.User", null=True, blank=True, on_delete=models.SET_NULL)
    decided_at = models.DateTimeField(null=True, blank=True)
    note = models.TextField(blank=True)

    class Meta:
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return f"Approval#{self.pk} {self.status}"


class Artifact(TimeStampedModel):
    """A file the run produced, stored in the run workspace."""

    run = models.ForeignKey(Run, on_delete=models.CASCADE, related_name="artifacts")
    step = models.ForeignKey(Step, null=True, blank=True, on_delete=models.SET_NULL)
    name = models.CharField(max_length=255)
    relative_path = models.CharField(max_length=500)
    sha256 = models.CharField(max_length=64, blank=True)
    size = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ("id",)

    def __str__(self) -> str:
        return self.name


class RunEvent(TimeStampedModel):
    """Timeline events streamed to the dashboard and websocket clients."""

    run = models.ForeignKey(Run, on_delete=models.CASCADE, related_name="events")
    event_type = models.CharField(max_length=40, db_index=True)
    payload = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ("id",)

    def __str__(self) -> str:
        return f"Run#{self.run_id} {self.event_type}"
