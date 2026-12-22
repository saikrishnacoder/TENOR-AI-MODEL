"""Retrieval evaluation metrics: recall@k, MRR, nDCG@k, citation precision."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, Field

from mie.knowledge.manager import KnowledgeManager
from mie.knowledge.schemas import validate_owner_id


class JudgedQuery(BaseModel):
    query: str = Field(min_length=1)
    expected_documents: list[str] = Field(
        default_factory=list,
        description="Expected source filenames; empty means the query is unanswerable.",
    )


class QueryScore(BaseModel):
    query: str
    expected_documents: list[str] = Field(default_factory=list)
    returned_documents: list[str] = Field(default_factory=list)
    expected_rank: int | None = None
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    ndcg_at_k: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    no_answer_correct: bool | None = None


class RetrievalEvaluationReport(BaseModel):
    k: int = Field(ge=1)
    query_count: int = Field(ge=0)
    answerable_count: int = Field(ge=0)
    unanswerable_count: int = Field(ge=0)
    mean_recall_at_k: float = Field(ge=0.0, le=1.0)
    mean_mrr: float = Field(ge=0.0, le=1.0)
    mean_ndcg_at_k: float = Field(ge=0.0, le=1.0)
    mean_citation_precision: float = Field(ge=0.0, le=1.0)
    no_answer_accuracy: float = Field(ge=0.0, le=1.0)
    queries: list[QueryScore] = Field(default_factory=list)


def recall_at_k(returned: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in returned[:k] if item in relevant)
    return min(1.0, hits / len(relevant))


def mrr(returned: Sequence[str], relevant: set[str]) -> float:
    for rank, item in enumerate(returned, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(returned: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(returned[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return min(1.0, dcg / ideal) if ideal > 0 else 0.0


def evaluate_retriever(
    manager: KnowledgeManager,
    owner_id: str,
    judged_queries: Sequence[JudgedQuery],
    *,
    k: int = 3,
    limit: int | None = None,
) -> RetrievalEvaluationReport:
    """Run judged queries against the real retriever and return per-query and mean scores."""
    owner = validate_owner_id(owner_id)
    if k < 1:
        raise ValueError("k must be at least 1")
    result_limit = limit if limit is not None else max(k, 5)
    filename_to_id = {
        document.filename: document.document_id for document in manager.list_documents(owner)
    }

    scores: list[QueryScore] = []
    answerable = 0
    unanswerable = 0
    no_answer_correct_count = 0

    for judged in judged_queries:
        relevant_ids: set[str] = set()
        for filename in judged.expected_documents:
            document_id = filename_to_id.get(filename)
            if document_id is None:
                raise ValueError(
                    f"Judged query expects {filename!r}, which is not ingested for this owner"
                )
            relevant_ids.add(document_id)

        search = manager.retrieve(owner, judged.query, limit=result_limit)
        returned_hit_ids = [hit.document_id for hit in search.hits]
        returned_documents = list(dict.fromkeys(returned_hit_ids))

        if not relevant_ids:
            unanswerable += 1
            no_answer_correct = not search.found
            if no_answer_correct:
                no_answer_correct_count += 1
            scores.append(
                QueryScore(
                    query=judged.query,
                    expected_documents=[],
                    returned_documents=[hit.filename for hit in search.hits],
                    expected_rank=None,
                    recall_at_k=0.0,
                    mrr=0.0,
                    ndcg_at_k=0.0,
                    citation_precision=1.0 if not search.hits else 0.0,
                    no_answer_correct=no_answer_correct,
                )
            )
            continue

        answerable += 1
        expected_rank = next(
            (
                rank
                for rank, doc_id in enumerate(returned_documents, start=1)
                if doc_id in relevant_ids
            ),
            None,
        )
        hits_in_relevant = sum(1 for doc_id in returned_hit_ids if doc_id in relevant_ids)
        citation_precision = hits_in_relevant / len(returned_hit_ids) if returned_hit_ids else 0.0
        scores.append(
            QueryScore(
                query=judged.query,
                expected_documents=judged.expected_documents,
                returned_documents=[hit.filename for hit in search.hits],
                expected_rank=expected_rank,
                recall_at_k=recall_at_k(returned_documents, relevant_ids, k),
                mrr=mrr(returned_documents, relevant_ids),
                ndcg_at_k=ndcg_at_k(returned_documents, relevant_ids, k),
                citation_precision=citation_precision,
                no_answer_correct=None,
            )
        )

    answerable_scores = [score for score in scores if score.no_answer_correct is None]

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return RetrievalEvaluationReport(
        k=k,
        query_count=len(scores),
        answerable_count=answerable,
        unanswerable_count=unanswerable,
        mean_recall_at_k=mean([score.recall_at_k for score in answerable_scores]),
        mean_mrr=mean([score.mrr for score in answerable_scores]),
        mean_ndcg_at_k=mean([score.ndcg_at_k for score in answerable_scores]),
        mean_citation_precision=mean([score.citation_precision for score in answerable_scores]),
        no_answer_accuracy=(no_answer_correct_count / unanswerable if unanswerable else 1.0),
        queries=scores,
    )
