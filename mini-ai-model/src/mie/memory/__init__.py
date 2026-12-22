"""Persistent memory engine: store, retrieve, update, summarise and forget."""

from __future__ import annotations

from mie.memory.manager import MemoryManager
from mie.memory.metrics import (
    JudgedQuery,
    QueryScore,
    RelevanceReport,
    evaluate_retriever,
    ndcg_at_k,
    recall_at_k,
)
from mie.memory.retriever import MemoryRetriever, RankingWeights
from mie.memory.schemas import (
    CATEGORIES,
    SESSION_SCOPED_CATEGORIES,
    MemoryCategory,
    MemoryHit,
    MemoryQuery,
    MemoryRecord,
    MemorySettings,
    MemoryStats,
    RetrievalResult,
    SessionSummaryResult,
)
from mie.memory.store import UNSET, MemoryStore, SQLiteMemoryStore
from mie.memory.summarise import MemorySummarizer

__all__ = [
    "CATEGORIES",
    "SESSION_SCOPED_CATEGORIES",
    "UNSET",
    "JudgedQuery",
    "MemoryCategory",
    "MemoryHit",
    "MemoryManager",
    "MemoryQuery",
    "MemoryRecord",
    "MemoryRetriever",
    "MemorySettings",
    "MemoryStats",
    "MemoryStore",
    "MemorySummarizer",
    "QueryScore",
    "RankingWeights",
    "RelevanceReport",
    "RetrievalResult",
    "SQLiteMemoryStore",
    "SessionSummaryResult",
    "evaluate_retriever",
    "ndcg_at_k",
    "recall_at_k",
]
