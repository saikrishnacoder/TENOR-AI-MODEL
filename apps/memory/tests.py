"""Memory service: three scopes, recall ranking and retention pruning."""
from __future__ import annotations

from datetime import timedelta

from django.test import TestCase, override_settings
from django.utils import timezone

from apps.memory.models import MemoryItem
from apps.memory.services import prune, recall, remember, remember_preference


@override_settings(AI_EMBEDDING_BACKEND="hashing")
class MemoryTests(TestCase):
    def test_remember_and_recall_semantically(self) -> None:
        remember(
            scope=MemoryItem.Scope.LONG,
            kind=MemoryItem.Kind.FACT,
            content="The production database runs PostgreSQL 16 on port 5432.",
            importance=0.7,
        )
        remember(
            scope=MemoryItem.Scope.LONG,
            kind=MemoryItem.Kind.FACT,
            content="The marketing site is a static Hugo build.",
            importance=0.3,
        )
        results = recall("which database do we run in production", limit=2)
        self.assertTrue(results)
        self.assertIn("PostgreSQL", results[0].content)

    def test_scope_filter_is_applied(self) -> None:
        remember(scope=MemoryItem.Scope.SHORT, kind=MemoryItem.Kind.MESSAGE, content="temporary task state about deploys")
        remember(scope=MemoryItem.Scope.LONG, kind=MemoryItem.Kind.FACT, content="permanent fact about deploys")
        short_only = recall("deploys", scopes=(MemoryItem.Scope.SHORT,))
        self.assertTrue(all(item.scope == "short" for item in short_only))

    def test_preferences_are_high_importance(self) -> None:
        item = remember_preference("Always answer in metric units.")
        self.assertEqual(item.kind, MemoryItem.Kind.PREFERENCE)
        self.assertGreaterEqual(item.importance, 0.8)

    def test_prune_removes_expired_short_term_items(self) -> None:
        expired = remember(
            scope=MemoryItem.Scope.SHORT,
            kind=MemoryItem.Kind.MESSAGE,
            content="old scratch state",
            expires_at=timezone.now() - timedelta(hours=1),
        )
        kept = remember(scope=MemoryItem.Scope.SHORT, kind=MemoryItem.Kind.MESSAGE, content="fresh scratch state")
        prune()
        self.assertFalse(MemoryItem.objects.filter(pk=expired.pk).exists())
        self.assertTrue(MemoryItem.objects.filter(pk=kept.pk).exists())

    def test_prune_caps_long_term_items(self) -> None:
        for position in range(6):
            remember(
                scope=MemoryItem.Scope.LONG,
                kind=MemoryItem.Kind.FACT,
                content=f"fact number {position}",
                importance=position / 10,
            )
        prune(long_term_max=3)
        self.assertEqual(MemoryItem.objects.filter(scope=MemoryItem.Scope.LONG).count(), 3)
        remaining = MemoryItem.objects.filter(scope=MemoryItem.Scope.LONG).values_list("importance", flat=True)
        self.assertTrue(all(value >= 0.3 for value in remaining))
