"""Relevance measurement for memory retrieval: recall@k and nDCG@k.

A judged query set maps each query to the ids of memories a person expects,
with an optional gain (2 = must return, 1 = acceptable). The report records the
numbers so a ranking change can be compared before and after.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from mie.memory.retriever import MemoryRetriever
from mie.memory.schemas import MemoryCategory


class JudgedQuery(BaseModel):
    query: str = ""
    #: memory id -> gain; ids not listed are irrelevant.
    relevant: dict[str, float] = Field(default_factory=dict)
    session_id: str | None = None
    categories: list[MemoryCategory] | None = None


class QueryScore(BaseModel):
    query: str
    recall_at_k: float
    ndcg_at_k: float
    returned_ids: list[str] = Field(default_factory=list)
    relevant_ids: list[str] = Field(default_factory=list)


class RelevanceReport(BaseModel):
    k: int
    queries: list[QueryScore] = Field(default_factory=list)
    mean_recall_at_k: float = 0.0
    mean_ndcg_at_k: float = 0.0

    @property
    def query_count(self) -> int:
        return len(self.queries)


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = {item for item in relevant_ids}
    if not relevant or k <= 0:
        return 0.0
    top = set(ranked_ids[:k])
    return len(top & relevant) / len(relevant)


def ndcg_at_k(ranked_ids: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    if k <= 0:
        return 0.0
    positive = {key: float(value) for key, value in gains.items() if value > 0}
    if not positive:
        return 0.0

    def dcg(ids: Sequence[str]) -> float:
        total = 0.0
        for rank, memory_id in enumerate(ids[:k]):
            gain = positive.get(memory_id)
            if gain:
                total += (2.0**gain - 1.0) / math.log2(rank + 2.0)
        return total

    ideal = dcg(sorted(positive, key=lambda key: -positive[key]))
    return dcg(ranked_ids) / ideal if ideal > 0 else 0.0


def evaluate_retriever(
    retriever: MemoryRetriever,
    owner_id: str,
    judged: Iterable[JudgedQuery],
    *,
    k: int = 5,
    **retrieve_kwargs: Any,
) -> RelevanceReport:
    """Score a judged query set without mutating access counts."""
    rows: list[QueryScore] = []
    for item in judged:
        kwargs: dict[str, Any] = dict(retrieve_kwargs)
        kwargs.setdefault("limit", max(k, 10))
        kwargs.setdefault("record_access", False)
        if item.session_id is not None:
            kwargs["session_id"] = item.session_id
        if item.categories is not None:
            kwargs["categories"] = item.categories
        result = retriever.retrieve(owner_id, item.query, **kwargs)
        returned = [hit.memory.id for hit in result.hits]
        rows.append(
            QueryScore(
                query=item.query,
                recall_at_k=recall_at_k(returned, item.relevant, k),
                ndcg_at_k=ndcg_at_k(returned, item.relevant, k),
                returned_ids=returned[:k],
                relevant_ids=list(item.relevant),
            )
        )
    count = len(rows)
    return RelevanceReport(
        k=k,
        queries=rows,
        mean_recall_at_k=round(sum(row.recall_at_k for row in rows) / count, 4) if count else 0.0,
        mean_ndcg_at_k=round(sum(row.ndcg_at_k for row in rows) / count, 4) if count else 0.0,
    )
