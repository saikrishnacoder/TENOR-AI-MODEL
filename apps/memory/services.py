"""Three-tier memory service.

- short-term: the active conversation and task state (expires quickly).
- long-term: episodic facts and user preferences, recalled by similarity.
- knowledge: pointers into the knowledge base (the documents themselves live
  in apps.knowledge; a Document-kind memory references them).

Retention is controlled: short-term items expire by ``expires_at``, and
``prune`` keeps only the most valuable items beyond the caps.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from django.utils import timezone

from apps.core.inference import embedder_for

from .models import MemoryItem


@dataclass(frozen=True)
class RecalledMemory:
    content: str
    scope: str
    kind: str
    score: float


def remember(
    *,
    scope: str,
    kind: str,
    content: str,
    importance: float = 0.5,
    run=None,
    user=None,
    metadata: dict | None = None,
    expires_at=None,
) -> MemoryItem:
    embedding = embedder_for().embed([content])[0] if content.strip() else []
    return MemoryItem.objects.create(
        scope=scope,
        kind=kind,
        content=content,
        importance=max(0.0, min(1.0, importance)),
        embedding=embedding,
        run=run if getattr(run, "pk", None) else None,
        user=user if getattr(user, "pk", None) else None,
        metadata=metadata or {},
        expires_at=expires_at,
    )


def recall(
    query: str,
    *,
    limit: int = 6,
    scopes: tuple[str, ...] | None = None,
    user=None,
) -> list[RecalledMemory]:
    queryset = MemoryItem.objects.all()
    if user is not None and getattr(user, "pk", None) and not getattr(user, "is_staff", False):
        queryset = queryset.filter(user=user)
    if scopes:
        queryset = queryset.filter(scope__in=scopes)
    queryset = queryset.exclude(scope=MemoryItem.Scope.SHORT, expires_at__lt=timezone.now())
    items = list(queryset[:2000])
    if not items:
        return []
    query_vector = np.asarray(embedder_for().embed([query])[0], dtype=np.float32)
    matrix = np.asarray([item.embedding or [0.0] for item in items], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
    norms[norms == 0] = 1e-9
    similarity = (matrix @ query_vector) / norms

    now = timezone.now()
    scored: list[RecalledMemory] = []
    for item, sim in zip(items, similarity):
        age_hours = max(0.0, (now - item.created_at).total_seconds() / 3600)
        recency = 1.0 / (1.0 + age_hours / 24.0)
        score = 0.7 * float(sim) + 0.2 * recency + 0.1 * item.importance
        if score > 0.08:
            scored.append(RecalledMemory(content=item.content, scope=item.scope, kind=item.kind, score=round(score, 4)))
    scored.sort(key=lambda memory: -memory.score)
    return scored[:limit]


def remember_task_outcome(run, *, importance: float = 0.6) -> MemoryItem | None:
    """Called at the end of a run: stores what was asked and what happened."""
    if not getattr(run, "pk", None):
        return None
    summary = f"Task: {run.objective}\nOutcome: {run.status}\nResult: {(run.result or '')[:1200]}"
    return remember(
        scope=MemoryItem.Scope.LONG,
        kind=MemoryItem.Kind.TASK_RESULT,
        content=summary,
        importance=importance,
        run=run,
        user=run.created_by,
        metadata={"run_id": run.pk},
    )


def remember_preference(text: str, *, user=None) -> MemoryItem:
    return remember(
        scope=MemoryItem.Scope.LONG,
        kind=MemoryItem.Kind.PREFERENCE,
        content=text,
        importance=0.8,
        user=user,
    )


def prune(*, short_term_max: int = 200, long_term_max: int = 1000, user=None) -> int:
    now = timezone.now()
    queryset = MemoryItem.objects.all()
    if user is not None and getattr(user, "pk", None) and not getattr(user, "is_staff", False):
        queryset = queryset.filter(user=user)
    deleted = queryset.filter(scope=MemoryItem.Scope.SHORT, expires_at__lt=now).delete()[0]
    for scope, cap in ((MemoryItem.Scope.SHORT, short_term_max), (MemoryItem.Scope.LONG, long_term_max)):
        ids = list(
            queryset.filter(scope=scope)
            .order_by("-importance", "-created_at")
            .values_list("id", flat=True)[cap:]
        )
        if ids:
            deleted += queryset.filter(id__in=ids).delete()[0]
    return deleted
