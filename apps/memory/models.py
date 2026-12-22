from __future__ import annotations

from django.db import models

from apps.core.models import TimeStampedModel


class MemoryItem(TimeStampedModel):
    """One memory record at one of the three memory levels."""

    class Scope(models.TextChoices):
        SHORT = "short", "Short-term"
        LONG = "long", "Long-term"
        KNOWLEDGE = "knowledge", "Knowledge"

    class Kind(models.TextChoices):
        MESSAGE = "message", "Conversation message"
        FACT = "fact", "Episodic fact"
        PREFERENCE = "preference", "User preference"
        TASK_RESULT = "task_result", "Task result summary"
        DOCUMENT = "document", "Document"

    scope = models.CharField(max_length=16, choices=Scope.choices, db_index=True)
    kind = models.CharField(max_length=16, choices=Kind.choices, db_index=True)
    content = models.TextField()
    importance = models.FloatField(default=0.5, help_text="0..1; higher items are kept longer")
    embedding = models.JSONField(default=list, blank=True)
    run = models.ForeignKey("agents.Run", null=True, blank=True, on_delete=models.SET_NULL, related_name="memories")
    user = models.ForeignKey("auth.User", null=True, blank=True, on_delete=models.CASCADE, related_name="memories")
    metadata = models.JSONField(default=dict, blank=True)
    expires_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ("-created_at",)
        indexes = [models.Index(fields=["scope", "kind"])]

    def __str__(self) -> str:
        return f"{self.scope}/{self.kind}: {self.content[:60]}"
