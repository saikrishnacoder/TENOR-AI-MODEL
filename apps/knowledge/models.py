from __future__ import annotations

from django.conf import settings
from django.db import models

from apps.core.models import TimeStampedModel


class Document(TimeStampedModel):
    """A knowledge-base item: uploaded document, pasted text or dataset card."""

    title = models.CharField(max_length=255)
    source = models.CharField(max_length=255, blank=True)
    content = models.TextField()
    metadata = models.JSONField(default=dict, blank=True)
    chunk_count = models.PositiveIntegerField(default=0)
    created_by = models.ForeignKey("auth.User", null=True, blank=True, on_delete=models.SET_NULL, related_name="documents")

    class Meta:
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return self.title


class Chunk(TimeStampedModel):
    """A retrieved unit with its embedding vector (JSON floats)."""

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="chunks")
    index = models.PositiveIntegerField()
    content = models.TextField()
    tokens = models.PositiveIntegerField(default=0)
    embedding = models.JSONField(default=list, blank=True)

    class Meta:
        ordering = ("document", "index")
        indexes = [models.Index(fields=["document", "index"])]

    def __str__(self) -> str:
        return f"{self.document.title}#{self.index}"


def max_chunk_chars() -> int:
    return int(getattr(settings, "AI_RAG_CHUNK_CHARS", 1200))
