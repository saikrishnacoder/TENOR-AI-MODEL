"""Ingestion and hybrid retrieval for the knowledge base.

Chunking is structure-aware (markdown headings and paragraphs first), chunks
are embedded once at ingest time, and search blends vector similarity with a
keyword overlap score so exact identifiers (function names, error codes) are
not lost to the embedding model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from apps.core.inference import embedder_for

from .models import Chunk, Document, max_chunk_chars

_HEADING = re.compile(r"^#{1,6}\s", re.MULTILINE)


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: int
    document_title: str
    index: int
    content: str
    score: float


def chunk_text(text: str, max_chars: int | None = None) -> list[str]:
    """Split on headings/paragraphs, then pack into <= max_chars windows."""
    limit = max_chars or max_chunk_chars()
    if not text.strip():
        return []
    sections: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            sections.append("\n\n".join(current).strip())
            current.clear()

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for paragraph in paragraphs:
        starts_heading = bool(_HEADING.match(paragraph))
        if starts_heading and current:
            flush()
        current.append(paragraph)
        joined = "\n\n".join(current)
        if len(joined) >= limit:
            flush()
    flush()

    # hard-split any section still over the limit, on a word boundary
    chunks: list[str] = []
    for section in sections:
        while len(section) > limit:
            cut = section.rfind(" ", 0, limit)
            cut = cut if cut > limit * 0.5 else limit
            chunks.append(section[:cut].strip())
            section = section[cut:].strip()
        if section:
            chunks.append(section)
    return [c for c in chunks if c]


def ingest_document(
    *,
    title: str,
    content: str,
    source: str = "",
    metadata: dict | None = None,
    user=None,
) -> Document:
    document = Document.objects.create(
        title=title,
        source=source,
        content=content,
        metadata=metadata or {},
        created_by=user if getattr(user, "pk", None) else None,
    )
    chunks = chunk_text(content)
    embeddings = embedder_for().embed(chunks) if chunks else []
    Chunk.objects.bulk_create(
        [
            Chunk(
                document=document,
                index=index,
                content=chunk,
                tokens=max(1, len(chunk) // 4),
                embedding=vector,
            )
            for index, (chunk, vector) in enumerate(zip(chunks, embeddings))
        ]
    )
    document.chunk_count = len(chunks)
    document.save(update_fields=("chunk_count", "updated_at"))
    return document


def _keyword_score(query: str, content: str) -> float:
    query_terms = {t for t in re.findall(r"\w+", query.lower()) if len(t) > 2}
    if not query_terms:
        return 0.0
    content_terms = set(re.findall(r"\w+", content.lower()))
    hits = sum(1 for term in query_terms if term in content_terms)
    return hits / len(query_terms)


def search(
    query: str,
    *,
    top_k: int = 5,
    document_id: int | None = None,
    user=None,
) -> list[RetrievedChunk]:
    chunks = Chunk.objects.select_related("document").all()
    if user is not None and getattr(user, "pk", None) and not getattr(user, "is_staff", False):
        chunks = chunks.filter(document__created_by=user)
    if document_id is not None:
        chunks = chunks.filter(document_id=document_id)
    chunks = list(chunks[:5000])  # bounded scan; pgvector replaces this at scale
    if not chunks:
        return []
    query_vector = np.asarray(embedder_for().embed([query])[0], dtype=np.float32)

    matrix = np.asarray([c.embedding or [0.0] for c in chunks], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
    norms[norms == 0] = 1e-9
    semantic = (matrix @ query_vector) / norms
    keyword = np.asarray([_keyword_score(query, c.content) for c in chunks], dtype=np.float32)
    combined = 0.65 * semantic + 0.35 * keyword

    order = np.argsort(-combined)[:top_k]
    return [
        RetrievedChunk(
            document_id=chunks[i].document_id,
            document_title=chunks[i].document.title,
            index=chunks[i].index,
            content=chunks[i].content,
            score=round(float(combined[i]), 4),
        )
        for i in order
        if combined[i] > 0.05
    ]


def context_block(results: list[RetrievedChunk], max_chars: int = 4000) -> str:
    """Render retrieval results as a citation block for prompts."""
    parts: list[str] = []
    used = 0
    for position, result in enumerate(results, start=1):
        citation = f"[{position}] {result.document_title}#chunk{result.index} (score {result.score})"
        body = result.content[: max_chars - used - len(citation) - 4]
        if not body:
            break
        parts.append(f"{citation}\n{body}")
        used += len(citation) + len(body) + 4
    return "\n\n".join(parts)
