"""Knowledge base: chunking, ingestion and hybrid retrieval."""
from __future__ import annotations

from django.test import TestCase, override_settings

from apps.knowledge.models import Chunk, Document
from apps.knowledge.services import chunk_text, ingest_document, search

RUNBOOK = """# Deployment

The service deploys with docker compose. Set DATABASE_URL and REDIS_URL first.

## Rollback

Run docker compose down, then redeploy the previous image tag. Never edit the
database by hand during a rollback.

# Security

API tokens are stored hashed. Rotate the Django secret key every quarter.
"""


@override_settings(AI_EMBEDDING_BACKEND="hashing")
class KnowledgeTests(TestCase):
    def test_chunking_splits_on_headings_and_respects_limit(self) -> None:
        chunks = chunk_text(RUNBOOK, max_chars=120)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(len(chunk) <= 120 for chunk in chunks))
        joined = " ".join(chunks)
        self.assertIn("Rollback", joined)
        self.assertIn("Security", joined)

    def test_ingest_embeds_every_chunk(self) -> None:
        document = ingest_document(title="Deployment runbook", content=RUNBOOK, source="test")
        self.assertEqual(document.chunk_count, Chunk.objects.filter(document=document).count())
        self.assertGreater(document.chunk_count, 0)
        self.assertTrue(all(len(chunk.embedding) == 384 for chunk in document.chunks.all()))

    def test_search_returns_the_relevant_document_first(self) -> None:
        runbook = ingest_document(title="Deployment runbook", content=RUNBOOK)
        policies = ingest_document(
            title="Expense policy", content="Receipts are required for expenses above twenty dollars. Submit within 30 days."
        )
        results = search("how do I roll back a deployment", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0].document_id, runbook.pk)
        self.assertNotEqual(results[0].document_id, policies.pk)

    def test_search_on_empty_base_is_safe(self) -> None:
        self.assertEqual(search("anything"), [])

    def test_metadata_filter_is_honoured(self) -> None:
        first = ingest_document(title="A", content="alpha beta gamma deployment", metadata={"team": "ops"})
        second = ingest_document(title="B", content="alpha beta gamma deployment", metadata={"team": "finance"})
        results = search("deployment", document_id=second.pk)
        self.assertEqual({result.document_id for result in results}, {second.pk})
        self.assertNotEqual(first.pk, second.pk)
