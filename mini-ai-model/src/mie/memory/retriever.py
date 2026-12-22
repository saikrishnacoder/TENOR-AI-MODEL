"""Memory retrieval: isolation-aware candidate filtering and explainable ranking.

Ranking is lexical BM25 over the owner's visible candidate set, followed by
small additive boosts applied last (exact phrase, recency, importance, access
count, category, pinned). Every hit carries its term matches and per-component
breakdown so a caller can see why it was returned.

No-invention guarantee: the retriever only scores records read from the store
for the same owner. A query whose terms match nothing stored returns zero hits
and ``found=False``; nothing is synthesised to fill the gap.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from datetime import datetime

from pydantic import BaseModel, Field

from mie.memory.schemas import (
    CATEGORIES,
    SESSION_SCOPED_CATEGORIES,
    MemoryHit,
    MemoryQuery,
    MemoryRecord,
    RetrievalResult,
    ensure_utc,
    utc_now,
    validate_owner_id,
)
from mie.memory.store import MemoryStore

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "should",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", text).lower()).strip()


def stem(token: str) -> str:
    """Light, deterministic suffix stripping shared by queries and documents."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(normalize_text(text)):
        if drop_stopwords and raw in STOPWORDS:
            continue
        tokens.append(stem(raw))
    return tokens


class RankingWeights(BaseModel):
    """Weights of the ranking formula; defaults sum slightly above 1 and clamp."""

    k1: float = Field(default=1.2, gt=0.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    lexical_weight: float = Field(default=0.60, ge=0.0)
    phrase_weight: float = Field(default=0.15, ge=0.0)
    recency_weight: float = Field(default=0.10, ge=0.0)
    half_life_days: float = Field(default=30.0, gt=0.0)
    importance_weight: float = Field(default=0.10, ge=0.0)
    access_weight: float = Field(default=0.03, ge=0.0)
    category_weight: float = Field(default=0.07, ge=0.0)
    pinned_weight: float = Field(default=0.03, ge=0.0)
    category_boosts: dict[str, float] = Field(
        default_factory=lambda: {
            "preference": 1.0,
            "project": 0.85,
            "knowledge": 0.70,
            "long_term": 0.60,
            "summary": 0.40,
            "short_term": 0.30,
        }
    )


def _visible_to_session(record: MemoryRecord, session_id: str | None) -> bool:
    """Owner-wide memories are visible everywhere; session-tied ones only there."""
    if record.category in SESSION_SCOPED_CATEGORIES:
        return session_id is not None and record.session_id == session_id
    if record.session_id is None:
        return True
    return session_id is not None and record.session_id == session_id


class MemoryRetriever:
    """Retrieves ranked, filterable, explanation-carrying memories for one owner."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        clock=None,
        weights: RankingWeights | None = None,
    ) -> None:
        self.store = store
        self.clock = clock or utc_now
        self.weights = weights or RankingWeights()

    def retrieve(
        self,
        owner_id: str,
        query: str = "",
        *,
        session_id: str | None = None,
        categories: list[str] | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.01,
        record_access: bool = True,
    ) -> RetrievalResult:
        owner = validate_owner_id(owner_id)
        q = MemoryQuery(
            query=query,
            session_id=session_id,
            categories=categories if categories is not None else None,
            tags=tags,
            limit=limit,
            min_score=min_score,
        )
        settings = self.store.get_settings(owner)
        if not settings.enabled:
            return RetrievalResult(
                owner_id=owner,
                query=q.query,
                session_id=q.session_id,
                enabled=False,
                found=False,
                note="Memory is disabled for this owner.",
            )

        requested = list(q.categories) if q.categories is not None else list(CATEGORIES)
        allowed = {c for c in requested if c not in settings.disabled_categories}
        now = ensure_utc(self.clock())

        candidates = [
            record
            for record in self.store.list_memories(
                owner, include_expired=False, now=now, tags=q.tags
            )
            if record.category in allowed
            and not record.is_expired(now)
            and _visible_to_session(record, q.session_id)
        ]
        if not candidates:
            return RetrievalResult(
                owner_id=owner,
                query=q.query,
                session_id=q.session_id,
                found=False,
                candidates=0,
                note=(
                    "No stored memories match this query."
                    if q.query
                    else "No stored memories are visible in this scope."
                ),
            )

        hits = self._rank(candidates, q, now)
        if record_access and hits:
            self.store.record_access(owner, [hit.memory.id for hit in hits], now)
            hits = [
                hit.model_copy(
                    update={
                        "memory": hit.memory.model_copy(
                            update={
                                "access_count": hit.memory.access_count + 1,
                                "last_accessed_at": now,
                            }
                        )
                    }
                )
                for hit in hits
            ]
        return RetrievalResult(
            owner_id=owner,
            query=q.query,
            session_id=q.session_id,
            found=bool(hits),
            hits=hits,
            candidates=len(candidates),
            note=None if hits else "No stored memories match this query.",
        )

    # ------------------------------------------------------------------ ranking
    def _rank(
        self, candidates: list[MemoryRecord], q: MemoryQuery, now: datetime
    ) -> list[MemoryHit]:
        w = self.weights
        query_terms: list[str] = []
        if q.query:
            normalized_query = normalize_text(q.query)
            query_terms = tokenize(q.query)
            if not query_terms:
                query_terms = tokenize(q.query, drop_stopwords=False)
            query_terms = list(dict.fromkeys(query_terms))
        else:
            normalized_query = ""

        doc_tokens: dict[str, list[str]] = {}
        term_freqs: dict[str, Counter[str]] = {}
        for record in candidates:
            tokens = tokenize(record.content)
            doc_tokens[record.id] = tokens
            term_freqs[record.id] = Counter(tokens)

        n_docs = len(candidates)
        avg_dl = sum(len(t) for t in doc_tokens.values()) / n_docs if n_docs else 1.0
        avg_dl = avg_dl or 1.0
        df = Counter()
        for tokens in doc_tokens.values():
            for term in set(tokens):
                df[term] += 1

        scored: list[MemoryHit] = []
        for record in candidates:
            tf = term_freqs[record.id]
            dl = len(doc_tokens[record.id])
            matched: list[str] = []
            bm25 = 0.0
            coverage = 0.0
            phrase = 0.0
            if query_terms:
                for term in query_terms:
                    count = tf.get(term, 0)
                    if not count:
                        continue
                    matched.append(term)
                    idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                    denom = count + w.k1 * (1.0 - w.b + w.b * dl / avg_dl)
                    bm25 += idf * (count * (w.k1 + 1.0)) / denom
                if not matched:
                    # Lexical miss: never surface a record for a query it does not match.
                    continue
                coverage = len(matched) / len(query_terms)
                phrase = (
                    1.0
                    if normalized_query and normalized_query in normalize_text(record.content)
                    else 0.0
                )
            lexical = (0.7 * (bm25 / (bm25 + 1.0)) + 0.3 * coverage) if query_terms else 0.0

            age_days = max(0.0, (now - record.updated_at).total_seconds() / 86_400.0)
            recency = 2.0 ** (-age_days / w.half_life_days)
            importance = record.importance
            access = min(1.0, math.log1p(record.access_count) / math.log1p(10))
            category = w.category_boosts.get(record.category, 0.0)
            pinned = 1.0 if record.pinned else 0.0

            score = (
                lexical * w.lexical_weight
                + phrase * w.phrase_weight
                + recency * w.recency_weight
                + importance * w.importance_weight
                + access * w.access_weight
                + category * w.category_weight
                + pinned * w.pinned_weight
            )
            score = round(min(1.0, max(0.0, score)), 6)
            if score < q.min_score or (score <= 0.0 and q.query):
                continue
            scored.append(
                MemoryHit(
                    memory=record,
                    score=score,
                    matched_terms=matched,
                    breakdown={
                        "lexical": round(lexical, 4),
                        "bm25": round(bm25, 4),
                        "coverage": round(coverage, 4),
                        "phrase": phrase,
                        "recency": round(recency, 4),
                        "importance": round(importance, 4),
                        "access": round(access, 4),
                        "category": category,
                        "pinned": pinned,
                    },
                    explanation=self._explain(
                        matched, query_terms, phrase, recency, importance, category, record
                    ),
                )
            )

        scored.sort(key=lambda hit: (-hit.score, -hit.memory.importance, hit.memory.id))
        return scored[: q.limit]

    @staticmethod
    def _explain(
        matched: list[str],
        query_terms: list[str],
        phrase: float,
        recency: float,
        importance: float,
        category: float,
        record: MemoryRecord,
    ) -> str:
        parts: list[str] = []
        if query_terms:
            parts.append(
                f"matched {len(matched)}/{len(query_terms)} query terms ({', '.join(matched)})"
            )
            if phrase:
                parts.append("exact phrase")
        else:
            parts.append("no query: ranked by importance and recency")
        parts.append(f"recency {recency:.2f}")
        parts.append(f"importance {importance:.2f}")
        parts.append(f"category {record.category} ({category:.2f})")
        if record.pinned:
            parts.append("pinned")
        return "; ".join(parts)
