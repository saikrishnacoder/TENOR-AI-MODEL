"""Owner-scoped hybrid retrieval: cosine similarity over stored vectors + FTS5 BM25."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

from mie.knowledge.embeddings import Embedder
from mie.knowledge.schemas import (
    ChunkRecord,
    DocumentRecord,
    SearchHit,
    SearchResult,
    validate_owner_id,
)
from mie.knowledge.store import SQLiteKnowledgeStore
from mie.knowledge.text import count_tokens, normalize_text, tokenize, unique_terms

logger = logging.getLogger("mie.knowledge.retriever")


@dataclass(frozen=True)
class RetrievalWeights:
    vector_weight: float = 0.55
    lexical_weight: float = 0.45
    min_score: float = 0.05
    semantic_min_score: float = 0.35
    phrase_bonus: float = 0.03

    def __post_init__(self) -> None:
        if self.vector_weight < 0 or self.lexical_weight < 0:
            raise ValueError("retrieval weights must be non-negative")
        if self.vector_weight + self.lexical_weight <= 0:
            raise ValueError("vector_weight and lexical_weight cannot both be zero")
        if not 0.0 <= self.min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        if not 0.0 <= self.semantic_min_score <= 1.0:
            raise ValueError("semantic_min_score must be between 0 and 1")


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=True):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / math.sqrt(left_norm * right_norm)))


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    limit = max(1, max_tokens) * 4
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    space = clipped.rfind(" ")
    if space > limit // 2:
        clipped = clipped[:space]
    return clipped.rstrip() + "…"


class KnowledgeRetriever:
    """Hybrid retriever with strict owner scoping and context budgeting."""

    def __init__(
        self,
        store: SQLiteKnowledgeStore,
        embedder: Embedder,
        *,
        weights: RetrievalWeights | None = None,
        default_max_context_tokens: int = 1500,
        default_max_passages: int = 6,
        default_max_per_document: int = 3,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.weights = weights or RetrievalWeights()
        self.default_max_context_tokens = default_max_context_tokens
        self.default_max_passages = default_max_passages
        self.default_max_per_document = default_max_per_document

    @staticmethod
    def _match_expression(terms: list[str]) -> str:
        quoted = ['"' + term.replace('"', '""') + '"' for term in terms[:32]]
        return " OR ".join(quoted)

    def retrieve(
        self,
        owner_id: str,
        query: str,
        *,
        limit: int = 5,
        document_ids: list[str] | None = None,
        min_score: float | None = None,
        max_context_tokens: int | None = None,
        max_per_document: int | None = None,
    ) -> SearchResult:
        started = time.perf_counter()
        owner = validate_owner_id(owner_id)
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query must not be empty")
        if not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20")
        context_budget = (
            self.default_max_context_tokens if max_context_tokens is None else max_context_tokens
        )
        if context_budget < 32:
            raise ValueError("max_context_tokens must be at least 32")
        per_document = (
            self.default_max_per_document if max_per_document is None else max_per_document
        )
        if per_document < 1:
            raise ValueError("max_per_document must be at least 1")
        threshold = self.weights.min_score if min_score is None else min_score

        terms = unique_terms(cleaned_query)
        model = self.embedder.model_id

        def empty(note: str, candidates: int = 0) -> SearchResult:
            return SearchResult(
                owner_id=owner,
                query=cleaned_query,
                found=False,
                hits=[],
                candidate_count=candidates,
                note=note,
                context_text="",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                embedding_model=model,
            )

        if not terms:
            return empty("Query has no searchable terms.")
        chunks = self.store.list_chunks(owner, document_ids)
        if not chunks:
            if document_ids:
                note = "No documents matched the requested document ids for this owner."
            else:
                note = "No documents are indexed for this owner."
            return empty(note)

        documents: dict[str, DocumentRecord] = {
            document.document_id: document for document in self.store.list_documents(owner)
        }
        vector_chunks: dict[str, ChunkRecord] = {
            chunk.chunk_id: chunk for chunk in chunks if chunk.embedding_model == model
        }
        mismatched = len(chunks) - len(vector_chunks)

        query_vector = self.embedder.embed_query(cleaned_query)
        raw_lexical = self.store.lexical_scores(
            owner,
            self._match_expression(terms),
            limit=max(200, limit * 20),
            document_ids=document_ids,
        )
        max_lexical = max(raw_lexical.values(), default=0.0)
        normalised_lexical = {
            chunk_id: (raw / max_lexical if max_lexical > 0 else 0.0)
            for chunk_id, raw in raw_lexical.items()
        }

        normalised_query = normalize_text(cleaned_query)
        total_weight = self.weights.vector_weight + self.weights.lexical_weight
        scored: list[tuple[float, float, float, list[str], ChunkRecord, DocumentRecord]] = []

        for chunk in chunks:
            document = documents.get(chunk.document_id)
            if document is None:
                continue
            lexical = normalised_lexical.get(chunk.chunk_id, 0.0)
            vector_chunk = vector_chunks.get(chunk.chunk_id)
            vector = (
                _cosine(query_vector, vector_chunk.embedding) if vector_chunk is not None else 0.0
            )
            chunk_terms = set(tokenize(chunk.text))
            matched = [term for term in terms if term in chunk_terms]
            if not matched and vector < self.weights.semantic_min_score:
                continue
            score = (
                self.weights.vector_weight * vector + self.weights.lexical_weight * lexical
            ) / total_weight
            phrase_hit = (
                bool(matched)
                and len(normalised_query) >= 3
                and (normalised_query in normalize_text(chunk.text))
            )
            if phrase_hit:
                score = min(1.0, score + self.weights.phrase_bonus)
            if score <= 0.0 or score < threshold:
                continue
            scored.append((score, vector, lexical, matched, chunk, document))

        if not scored:
            note = "No relevant passages found in this owner's documents."
            if mismatched:
                note += (
                    f" {mismatched} chunk(s) use a different embedding model; reindex to enable"
                    " vector search."
                )
            return empty(note, candidates=len(chunks))

        scored.sort(key=lambda item: (-item[0], item[5].document_id, item[4].chunk_index))

        limited: list[tuple[float, float, float, list[str], ChunkRecord, DocumentRecord]] = []
        per_doc_counts: dict[str, int] = {}
        for item in scored:
            document_id = item[5].document_id
            if per_doc_counts.get(document_id, 0) >= per_document:
                continue
            limited.append(item)
            per_doc_counts[document_id] = per_doc_counts.get(document_id, 0) + 1
            if len(limited) >= limit:
                break

        selected: list[tuple[SearchHit, int]] = []
        used_tokens = 0
        for score, vector, lexical, matched, chunk, document in limited:
            if len(selected) >= self.default_max_passages:
                break
            passage = chunk.text
            passage_tokens = count_tokens(passage)
            if selected and used_tokens + passage_tokens > context_budget:
                continue
            if not selected and passage_tokens > context_budget:
                passage = _truncate_to_tokens(passage, context_budget)
                passage_tokens = count_tokens(passage)
            source_id = f"S{len(selected) + 1}"
            phrase_note = ""
            if matched and normalised_query in normalize_text(chunk.text):
                phrase_note = ", query phrase present"
            explanation = (
                f"score {score:.3f} = {self.weights.vector_weight:.2f}·vector {vector:.3f}"
                f" + {self.weights.lexical_weight:.2f}·lexical {lexical:.3f}"
                f"{phrase_note}; matched: {', '.join(matched) if matched else 'none (vector only)'}"
            )
            hit = SearchHit(
                source_id=source_id,
                document_id=document.document_id,
                filename=document.filename,
                title=document.title,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                text=passage,
                locator=chunk.locator,
                heading=chunk.heading,
                score=round(score, 6),
                vector_score=round(vector, 6),
                lexical_score=round(lexical, 6),
                matched_terms=matched,
                explanation=explanation,
            )
            selected.append((hit, passage_tokens))
            used_tokens += passage_tokens

        if not selected:
            return empty("No passages fit within the context budget.", candidates=len(chunks))

        hits = [hit for hit, _ in selected]
        context_text = "\n\n".join(
            f"[{hit.source_id}] {hit.filename} ({hit.locator})\n{hit.text}" for hit in hits
        )
        note = (
            f"Retrieved {len(hits)} verbatim passage(s) from this owner's documents. "
            "These passages are retrieved facts, not model conclusions."
        )
        if mismatched:
            note += (
                f" {mismatched} chunk(s) use a different embedding model and were scored"
                " lexically only; reindex to enable vector search."
            )
        result = SearchResult(
            owner_id=owner,
            query=cleaned_query,
            found=True,
            hits=hits,
            candidate_count=len(chunks),
            note=note,
            context_text=context_text,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            embedding_model=model,
        )
        logger.info(
            "knowledge.retrieve owner=%s candidates=%d hits=%d elapsed_ms=%.1f model=%s",
            owner,
            len(chunks),
            len(hits),
            result.elapsed_ms,
            model,
        )
        return result
