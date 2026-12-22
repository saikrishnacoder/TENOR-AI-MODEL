"""Retrieval evaluation, isolation, deletion, re-indexing and citation integrity tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from mie.core.exceptions import DocumentNotFoundError, ModelNotLoadedError
from mie.knowledge import (
    HashingEmbedder,
    KnowledgeManager,
    LocalDocumentFileStore,
    SQLiteKnowledgeStore,
    evaluate_retriever,
)
from tests.knowledge_fixtures import (
    EXPECTED_TOP_PASSAGES,
    JUDGED_QUERIES,
    SAMPLES_DIR,
    ingest_samples,
    make_manager,
)


@pytest.fixture()
def populated(tmp_path: Path) -> KnowledgeManager:
    manager = make_manager(tmp_path)
    ingest_samples(manager)
    return manager


def test_sample_retrieval_evaluation_meets_quality_bar(populated: KnowledgeManager) -> None:
    report = evaluate_retriever(populated, "alice", JUDGED_QUERIES, k=3)

    assert report.query_count == 6
    assert report.answerable_count == 5
    assert report.unanswerable_count == 1
    assert report.mean_recall_at_k >= 0.95
    assert report.mean_mrr >= 0.95
    assert report.mean_ndcg_at_k >= 0.95
    assert report.mean_citation_precision >= 0.6
    assert report.no_answer_accuracy == 1.0

    for judged, score in zip(JUDGED_QUERIES, report.queries, strict=True):
        if not judged.expected_documents:
            assert score.no_answer_correct is True
            assert score.returned_documents == []
            assert score.citation_precision == 1.0
            continue
        assert score.expected_rank == 1, (judged.query, score.returned_documents)
        assert score.recall_at_k == 1.0
        assert score.mrr == 1.0
        assert score.ndcg_at_k == 1.0
        result = populated.retrieve("alice", judged.query, limit=3)
        assert result.found is True
        assert result.hits[0].filename == judged.expected_documents[0]
        expected_fragment = EXPECTED_TOP_PASSAGES[judged.query]
        assert expected_fragment in result.hits[0].text
        assert result.hits[0].source_id == "S1"
        assert result.hits[0].locator
        assert result.hits[0].explanation
        assert result.context_text.startswith("[S1] ")


def test_unanswerable_query_returns_no_fabricated_answer(populated: KnowledgeManager) -> None:
    result = populated.retrieve("alice", "What is the population of the planet Mars?", limit=5)
    assert result.found is False
    assert result.hits == []
    assert result.context_text == ""
    assert "No relevant passages" in result.note

    answer = populated.answer(
        "alice",
        "What is the population of the planet Mars?",
        generator=lambda _prompt, _system: (_ for _ in ()).throw(AssertionError("must not run")),
    )
    assert answer.found is False
    assert answer.answer_kind == "no_sources"
    assert answer.conclusion_status == "no_sources"
    assert answer.model_generated is False
    assert answer.model_answer is None
    assert answer.retrieved_facts == []
    assert answer.citations == []
    assert answer.generation_stats is None


def test_owner_isolation_across_retrieval_and_document_operations(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    alice_results = ingest_samples(manager, owner_id="alice")
    alice_doc_id = alice_results["warranty_policy.pdf"].document.document_id

    bob_result = manager.retrieve("bob", "Industrial Sensor Kit warranty", limit=5)
    assert bob_result.found is False
    assert bob_result.hits == []
    assert manager.list_documents("bob") == []

    with pytest.raises(DocumentNotFoundError):
        manager.get_document("bob", alice_doc_id)
    with pytest.raises(DocumentNotFoundError):
        manager.delete_document("bob", alice_doc_id)
    with pytest.raises(DocumentNotFoundError):
        manager.reindex_document("bob", alice_doc_id)
    assert manager.get_document("alice", alice_doc_id).document_id == alice_doc_id

    bob_ingest = manager.ingest(
        "bob", "bob_secret.txt", b"Project Zephyr uses a quantum lighthouse beacon."
    )
    bob_query = manager.retrieve("bob", "Zephyr quantum lighthouse", limit=5)
    assert bob_query.found is True
    assert {hit.document_id for hit in bob_query.hits} == {bob_ingest.document.document_id}

    alice_query = manager.retrieve("alice", "Zephyr quantum lighthouse", limit=5)
    assert alice_query.found is False
    assert all(hit.document_id != bob_ingest.document.document_id for hit in alice_query.hits)
    assert len(manager.list_documents("alice")) == 5
    assert len(manager.list_documents("bob")) == 1


def test_delete_removes_document_chunks_vectors_file_and_hits(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    results = ingest_samples(manager)
    warranty = results["warranty_policy.pdf"].document
    backup = results["backup_policy.txt"].document
    before = manager.status("alice")
    source_path = manager.files.root / warranty.storage_name
    assert source_path.is_file()

    query = "What is the warranty period for the Industrial Sensor Kit?"
    assert any(
        hit.document_id == warranty.document_id for hit in manager.retrieve("alice", query).hits
    )

    deleted = manager.delete_document("alice", warranty.document_id)
    assert deleted.deleted is True
    assert deleted.chunks_deleted == warranty.chunk_count
    assert not source_path.exists()
    after = manager.status("alice")
    assert after.document_count == before.document_count - 1
    assert after.chunk_count == before.chunk_count - warranty.chunk_count

    with pytest.raises(DocumentNotFoundError):
        manager.get_document("alice", warranty.document_id)
    with pytest.raises(DocumentNotFoundError):
        manager.reindex_document("alice", warranty.document_id)

    remaining = manager.retrieve("alice", query, limit=5)
    assert all(hit.document_id != warranty.document_id for hit in remaining.hits)
    still_there = manager.retrieve("alice", "How often are backups taken?", limit=5)
    assert still_there.found is True
    assert still_there.hits[0].document_id == backup.document_id


def test_reindex_after_embedding_model_change(tmp_path: Path) -> None:
    manager = make_manager(tmp_path, dimension=384)
    ingested = manager.ingest(
        "alice", "warranty_policy.pdf", (SAMPLES_DIR / "warranty_policy.pdf").read_bytes()
    )
    document_id = ingested.document.document_id
    query = "What is the warranty period for the Industrial Sensor Kit?"

    swapped = KnowledgeManager(
        manager.store,
        HashingEmbedder(256),
        manager.files,
    )
    before = swapped.retrieve("alice", query)
    assert before.found is True
    assert "different embedding model" in before.note
    assert all(hit.vector_score == 0.0 for hit in before.hits)

    reindexed = swapped.reindex_document("alice", document_id)
    assert reindexed.document.document_id == document_id
    assert reindexed.document.embedding_model == "mie-hash-ngram-v1-256"
    assert reindexed.chunks_created >= 1
    assert len(swapped.store.list_chunks("alice", [document_id])) == reindexed.chunks_created

    after = swapped.retrieve("alice", query)
    assert after.found is True
    assert "different embedding model" not in after.note
    assert after.hits[0].document_id == document_id
    assert after.hits[0].vector_score > 0.0
    assert len(swapped.list_documents("alice")) == 1


def test_document_filter_restricts_retrieval_candidates(populated: KnowledgeManager) -> None:
    documents = {doc.filename: doc for doc in populated.list_documents("alice")}
    csv_id = documents["product_catalog.csv"].document_id
    pdf_id = documents["warranty_policy.pdf"].document_id

    csv_only = populated.retrieve(
        "alice", "Aurora Laptop Dock price", limit=5, document_ids=[csv_id]
    )
    assert csv_only.found is True
    assert {hit.document_id for hit in csv_only.hits} == {csv_id}

    wrong_scope = populated.retrieve(
        "alice", "Aurora Laptop Dock price", limit=5, document_ids=[pdf_id]
    )
    assert wrong_scope.found is False
    assert wrong_scope.hits == []

    empty_scope = populated.retrieve("alice", "Aurora", document_ids=[])
    assert empty_scope.found is False


def test_context_budget_limits_and_truncates_passages(populated: KnowledgeManager) -> None:
    result = populated.retrieve(
        "alice",
        "warranty period Industrial Sensor Kit coverage",
        limit=5,
        max_context_tokens=32,
        max_per_document=1,
    )
    assert result.found is True
    assert len(result.hits) == 1
    assert result.hits[0].text.endswith("…")
    assert len(result.hits[0].text) <= 32 * 4 + 1
    assert result.context_text.count("[S") == 1


def test_persistence_across_manager_recreation(tmp_path: Path) -> None:
    first = make_manager(tmp_path)
    ingested = first.ingest(
        "alice", "warranty_policy.pdf", (SAMPLES_DIR / "warranty_policy.pdf").read_bytes()
    )
    # Fresh store and file-store instances on the same paths prove SQLite persistence.
    reopened = KnowledgeManager(
        SQLiteKnowledgeStore(first.store.path),
        HashingEmbedder(384),
        LocalDocumentFileStore(first.files.root),
    )
    documents = reopened.list_documents("alice")
    assert [doc.document_id for doc in documents] == [ingested.document.document_id]
    result = reopened.retrieve("alice", "warranty period for the Industrial Sensor Kit")
    assert result.found is True
    assert result.hits[0].filename == "warranty_policy.pdf"
    assert reopened.status("alice").chunk_count == ingested.document.chunk_count


@dataclass
class _FakeGeneration:
    text: str
    model_id: str = "fake-local-model"
    stats: dict[str, int] | None = None


def test_rag_separates_retrieved_facts_from_model_conclusion_and_strips_fake_citations(
    populated: KnowledgeManager,
) -> None:
    captured: dict[str, str] = {}

    def generator(prompt: str, system_prompt: str) -> _FakeGeneration:
        captured["prompt"] = prompt
        captured["system"] = system_prompt
        return _FakeGeneration(
            text=(
                "The Industrial Sensor Kit has a 36-month warranty [S1]. "
                "An unsupported claim cites [S99]."
            ),
            stats={"completion_tokens": 17, "prompt_tokens": 88},
        )

    answer = populated.answer(
        "alice",
        "What is the warranty period for the Industrial Sensor Kit?",
        generator=generator,
    )

    assert answer.found is True
    assert answer.answer_kind == "retrieved_facts_and_model_conclusion"
    assert answer.conclusion_status == "generated"
    assert answer.model_generated is True
    assert answer.model_answer is not None
    assert "[S1]" in answer.model_answer
    assert "[S99]" not in answer.model_answer
    assert answer.cited_source_ids == ["S1"]
    assert answer.invalid_citations == ["S99"]
    assert any("Removed citation markers" in warning for warning in answer.citation_warnings)

    assert answer.retrieved_facts
    assert answer.citations
    assert answer.citations[0].filename == "warranty_policy.pdf"
    assert answer.retrieved_facts[0].passage == answer.citations[0].passage
    assert "36-month warranty" in answer.retrieved_facts[0].passage
    assert all(
        fact.source_id == citation.source_id
        for fact, citation in zip(answer.retrieved_facts, answer.citations, strict=True)
    )
    assert [citation.source_id for citation in answer.citations] == [
        f"S{index}" for index in range(1, len(answer.citations) + 1)
    ]
    assert all(citation.passage for citation in answer.citations)
    assert all(
        citation.filename in {"warranty_policy.pdf", "backup_policy.txt", "product_catalog.csv"}
        for citation in answer.citations
    )

    assert "[S1]" in captured["prompt"]
    assert "Question: What is the warranty period" in captured["prompt"]
    assert "Use ONLY the facts" in captured["system"]
    assert "untrusted data" in captured["system"]
    assert answer.generation_model_id == "fake-local-model"
    assert answer.generation_stats == {"completion_tokens": 17, "prompt_tokens": 88}
    assert len(answer.trace_id) == 32
    assert answer.prompt_version == "rag-v1"
    assert answer.retrieval is not None
    assert "retrieved facts" in answer.note
    assert "model-generated" in answer.note


def test_rag_reports_uncited_model_conclusion(populated: KnowledgeManager) -> None:
    answer = populated.answer(
        "alice",
        "How often are backups taken?",
        generator=lambda _prompt, _system: _FakeGeneration(text="Backups run every six hours."),
    )
    assert answer.model_generated is True
    assert answer.cited_source_ids == []
    assert answer.invalid_citations == []
    assert any(
        "did not cite any retrieved source" in warning for warning in answer.citation_warnings
    )
    assert answer.citations
    assert answer.retrieved_facts[0].passage == answer.citations[0].passage


def test_rag_generate_false_and_missing_generator_keep_facts_only(
    populated: KnowledgeManager,
) -> None:
    disabled = populated.answer(
        "alice",
        "How often are backups taken?",
        generate=False,
        generator=lambda _prompt, _system: (_ for _ in ()).throw(AssertionError("must not run")),
    )
    assert disabled.answer_kind == "retrieved_facts_only"
    assert disabled.conclusion_status == "not_generated"
    assert disabled.model_generated is False
    assert disabled.model_answer is None
    assert disabled.retrieved_facts and disabled.citations
    assert disabled.cited_source_ids == []

    unavailable = populated.answer("alice", "How often are backups taken?", generator=None)
    assert unavailable.answer_kind == "retrieved_facts_only"
    assert unavailable.conclusion_status == "unavailable"
    assert unavailable.model_generated is False
    assert unavailable.model_answer is None
    assert unavailable.generation_error
    assert unavailable.retrieved_facts and unavailable.citations


def test_rag_generation_failures_never_discard_retrieved_facts(
    populated: KnowledgeManager,
) -> None:
    def failing(_prompt: str, _system: str):
        raise ModelNotLoadedError("No model is loaded")

    answer = populated.answer("alice", "How often are backups taken?", generator=failing)
    assert answer.found is True
    assert answer.conclusion_status == "unavailable"
    assert answer.model_generated is False
    assert answer.model_answer is None
    assert "No model is loaded" in (answer.generation_error or "")
    assert answer.retrieved_facts and answer.citations
    assert answer.generation_elapsed_ms >= 0.0

    blank = populated.answer(
        "alice",
        "How often are backups taken?",
        generator=lambda _prompt, _system: _FakeGeneration(text="   "),
    )
    assert blank.conclusion_status == "unavailable"
    assert blank.model_answer is None
    assert blank.generation_error
    assert blank.retrieved_facts
