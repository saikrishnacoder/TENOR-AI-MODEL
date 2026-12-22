"""KnowledgeManager: ingestion, storage, re-indexing, retrieval and grounded answers."""

from __future__ import annotations

import hashlib
import logging
import math
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Any

from mie.config.settings import Settings
from mie.core.exceptions import (
    DocumentEmptyError,
    DocumentTooLargeError,
    EmbeddingError,
    KnowledgeStoreError,
    MieError,
)
from mie.knowledge.chunking import chunk_document
from mie.knowledge.embeddings import Embedder, build_embedder
from mie.knowledge.extractors import extract_document
from mie.knowledge.rag import Generator, RAGAnswerer
from mie.knowledge.retriever import KnowledgeRetriever, RetrievalWeights
from mie.knowledge.schemas import (
    ChunkDraft,
    ChunkRecord,
    DeleteResult,
    DocumentRecord,
    IngestResult,
    KnowledgeStatus,
    RAGAnswer,
    ReindexResult,
    SearchResult,
    detect_format,
    sanitize_filename,
    utc_now,
    validate_owner_id,
)
from mie.knowledge.store import LocalDocumentFileStore, SQLiteKnowledgeStore

logger = logging.getLogger("mie.knowledge.manager")

_EMBED_BATCH_SIZE = 64


class KnowledgeManager:
    """Single entry point for knowledge operations, scoped by owner on every call."""

    def __init__(
        self,
        store: SQLiteKnowledgeStore,
        embedder: Embedder,
        files: LocalDocumentFileStore,
        *,
        chunk_tokens: int = 300,
        chunk_overlap_tokens: int = 50,
        max_upload_bytes: int = 20_971_520,
        max_context_tokens: int = 1500,
        max_passages: int = 6,
        max_per_document: int = 3,
        min_score: float = 0.05,
        vector_weight: float = 0.55,
        lexical_weight: float = 0.45,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if chunk_tokens < 32:
            raise ValueError("chunk_tokens must be at least 32")
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_tokens:
            raise ValueError("chunk_overlap_tokens must be >= 0 and less than chunk_tokens")
        if max_upload_bytes < 1:
            raise ValueError("max_upload_bytes must be positive")
        if max_context_tokens < 32:
            raise ValueError("max_context_tokens must be at least 32")
        if max_passages < 1:
            raise ValueError("max_passages must be at least 1")
        if max_per_document < 1:
            raise ValueError("max_per_document must be at least 1")
        self.store = store
        self.embedder = embedder
        self.files = files
        self.chunk_tokens = chunk_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.max_upload_bytes = max_upload_bytes
        self.max_context_tokens = max_context_tokens
        self.max_passages = max_passages
        self.max_per_document = max_per_document
        self._clock = clock
        weights = RetrievalWeights(
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
            min_score=min_score,
        )
        self.retriever = KnowledgeRetriever(
            store,
            embedder,
            weights=weights,
            default_max_context_tokens=max_context_tokens,
            default_max_passages=max_passages,
            default_max_per_document=max_per_document,
        )
        self.answerer = RAGAnswerer(self.retriever)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        store: SQLiteKnowledgeStore | None = None,
        embedder: Embedder | None = None,
        files: LocalDocumentFileStore | None = None,
    ) -> KnowledgeManager:
        resolved_embedder = embedder or build_embedder(
            backend=settings.embedding_backend,
            model_path=settings.embedding_model_path,
            dimensions=settings.embedding_dimensions,
            threads=settings.embedding_threads,
        )
        return cls(
            store or SQLiteKnowledgeStore(settings.knowledge_database_path),
            resolved_embedder,
            files or LocalDocumentFileStore(settings.knowledge_files_directory),
            chunk_tokens=settings.knowledge_chunk_tokens,
            chunk_overlap_tokens=settings.knowledge_chunk_overlap_tokens,
            max_upload_bytes=settings.knowledge_max_upload_bytes,
            max_context_tokens=settings.knowledge_max_context_tokens,
            max_passages=settings.knowledge_max_passages,
            max_per_document=3,
            min_score=settings.knowledge_min_score,
            vector_weight=settings.knowledge_vector_weight,
            lexical_weight=settings.knowledge_lexical_weight,
        )

    @property
    def embedding_model(self) -> str:
        return self.embedder.model_id

    @property
    def embedding_backend(self) -> str:
        return self.embedder.backend

    @property
    def embedding_dimension(self) -> int:
        return self.embedder.dimension

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            raise EmbeddingError("No text chunks were available for embedding")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[start : start + _EMBED_BATCH_SIZE]
            try:
                batch_vectors = self.embedder.embed_documents(batch)
            except MieError:
                raise
            except Exception as exc:  # noqa: BLE001 - normalise backend failures
                raise EmbeddingError(f"Embedding failed: {exc}") from exc
            if len(batch_vectors) != len(batch):
                raise EmbeddingError(
                    "Embedding model returned a different number of vectors than inputs"
                )
            for vector in batch_vectors:
                if not isinstance(vector, (list, tuple)) or not vector:
                    raise EmbeddingError("Embedding model returned an empty vector")
                converted: list[float] = []
                for value in vector:
                    try:
                        number = float(value)
                    except (TypeError, ValueError) as exc:
                        raise EmbeddingError(
                            "Embedding vector contains a non-numeric value"
                        ) from exc
                    if not math.isfinite(number):
                        raise EmbeddingError("Embedding vector contains a non-finite value")
                    converted.append(number)
                vectors.append(converted)
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1:
            raise EmbeddingError("Embedding model returned inconsistent vector dimensions")
        return vectors

    def _chunk_records(
        self,
        *,
        document_id: str,
        owner_id: str,
        drafts: list[ChunkDraft],
        vectors: list[list[float]],
    ) -> list[ChunkRecord]:
        dimension = len(vectors[0])
        return [
            ChunkRecord(
                chunk_id=f"chk_{uuid.uuid4().hex}",
                document_id=document_id,
                owner_id=owner_id,
                chunk_index=draft.chunk_index,
                text=draft.text,
                token_count=draft.token_count,
                char_count=draft.char_count,
                locator=draft.locator,
                heading=draft.heading,
                content_hash=draft.content_hash,
                embedding_model=self.embedder.model_id,
                embedding_dim=dimension,
                embedding=vector,
            )
            for draft, vector in zip(drafts, vectors, strict=True)
        ]

    def ingest(
        self,
        owner_id: str,
        filename: str,
        data: bytes,
        *,
        content_type: str | None = None,
    ) -> IngestResult:
        started = time.perf_counter()
        owner = validate_owner_id(owner_id)
        clean_name = sanitize_filename(filename)
        fmt = detect_format(clean_name)
        if not data:
            raise DocumentEmptyError("Document is empty", filename=clean_name)
        if len(data) > self.max_upload_bytes:
            raise DocumentTooLargeError(
                f"Document is larger than the {self.max_upload_bytes}-byte upload limit",
                filename=clean_name,
                size_bytes=len(data),
                max_bytes=self.max_upload_bytes,
            )

        extracted = extract_document(clean_name, data)
        drafts = chunk_document(
            extracted,
            chunk_tokens=self.chunk_tokens,
            overlap_tokens=self.chunk_overlap_tokens,
        )
        if not drafts:
            raise DocumentEmptyError("Document produced no text chunks", filename=clean_name)
        vectors = self._embed_texts([draft.text for draft in drafts])

        document_id = f"doc_{uuid.uuid4().hex}"
        suffix = clean_name.rsplit(".", 1)[-1].lower()
        storage_name = f"{document_id}.{suffix}"
        chunks = self._chunk_records(
            document_id=document_id, owner_id=owner, drafts=drafts, vectors=vectors
        )
        now = self._clock()
        metadata: dict[str, Any] = dict(extracted.metadata)
        metadata["content_type"] = content_type or "application/octet-stream"
        record = DocumentRecord(
            document_id=document_id,
            owner_id=owner,
            filename=clean_name,
            title=extracted.title,
            format=fmt,
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            chunk_count=len(chunks),
            embedding_model=self.embedder.model_id,
            created_at=now,
            updated_at=now,
            metadata=metadata,
            storage_name=storage_name,
        )

        self.files.save(storage_name, data)
        try:
            self.store.insert_document(record, chunks)
        except Exception:
            try:
                self.files.delete(storage_name)
            except KnowledgeStoreError:
                logger.warning("Could not remove orphaned source file %s", storage_name)
            raise
        duration_ms = (time.perf_counter() - started) * 1000.0
        result = IngestResult(
            document=record,
            chunks_created=len(chunks),
            characters=sum(len(draft.text) for draft in drafts),
            tokens=sum(draft.token_count for draft in drafts),
            duration_ms=duration_ms,
            warnings=extracted.warnings,
        )
        logger.info(
            "knowledge.ingest owner=%s document=%s format=%s bytes=%d chunks=%d "
            "model=%s elapsed_ms=%.1f",
            owner,
            document_id,
            fmt,
            len(data),
            len(chunks),
            self.embedder.model_id,
            duration_ms,
        )
        return result

    def list_documents(self, owner_id: str) -> list[DocumentRecord]:
        return self.store.list_documents(validate_owner_id(owner_id))

    def get_document(self, owner_id: str, document_id: str) -> DocumentRecord:
        return self.store.get_document(validate_owner_id(owner_id), document_id)

    def delete_document(self, owner_id: str, document_id: str) -> DeleteResult:
        owner = validate_owner_id(owner_id)
        document = self.store.get_document(owner, document_id)
        chunks_deleted = self.store.delete_document(owner, document_id)
        try:
            self.files.delete(document.storage_name)
        except KnowledgeStoreError:
            logger.warning(
                "knowledge.delete owner=%s document=%s source file cleanup failed",
                owner,
                document_id,
                exc_info=True,
            )
        logger.info(
            "knowledge.delete owner=%s document=%s chunks=%d",
            owner,
            document_id,
            chunks_deleted,
        )
        return DeleteResult(document_id=document_id, deleted=True, chunks_deleted=chunks_deleted)

    def reindex_document(self, owner_id: str, document_id: str) -> ReindexResult:
        started = time.perf_counter()
        owner = validate_owner_id(owner_id)
        record = self.store.get_document(owner, document_id)
        data = self.files.load(record.storage_name)
        extracted = extract_document(record.filename, data)
        drafts = chunk_document(
            extracted,
            chunk_tokens=self.chunk_tokens,
            overlap_tokens=self.chunk_overlap_tokens,
        )
        if not drafts:
            raise DocumentEmptyError("Document produced no text chunks", filename=record.filename)
        vectors = self._embed_texts([draft.text for draft in drafts])
        chunks = self._chunk_records(
            document_id=document_id, owner_id=owner, drafts=drafts, vectors=vectors
        )
        metadata: dict[str, Any] = dict(extracted.metadata)
        metadata["content_type"] = record.metadata.get("content_type", "application/octet-stream")
        updated = self.store.replace_document_chunks(
            owner,
            document_id,
            title=extracted.title,
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            chunks=chunks,
            embedding_model=self.embedder.model_id,
            metadata=metadata,
            storage_name=record.storage_name,
            updated_at=self._clock(),
        )
        duration_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "knowledge.reindex owner=%s document=%s chunks=%d model=%s elapsed_ms=%.1f",
            owner,
            document_id,
            len(chunks),
            self.embedder.model_id,
            duration_ms,
        )
        return ReindexResult(
            document=updated,
            chunks_created=len(chunks),
            characters=sum(len(draft.text) for draft in drafts),
            tokens=sum(draft.token_count for draft in drafts),
            duration_ms=duration_ms,
            warnings=extracted.warnings,
        )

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
        return self.retriever.retrieve(
            owner_id,
            query,
            limit=limit,
            document_ids=document_ids,
            min_score=min_score,
            max_context_tokens=max_context_tokens,
            max_per_document=(
                self.max_per_document if max_per_document is None else max_per_document
            ),
        )

    def answer(
        self,
        owner_id: str,
        query: str,
        *,
        limit: int = 5,
        document_ids: list[str] | None = None,
        min_score: float | None = None,
        max_context_tokens: int | None = None,
        max_per_document: int | None = None,
        generate: bool = True,
        generator: Generator | None = None,
    ) -> RAGAnswer:
        return self.answerer.answer(
            owner_id,
            query,
            limit=limit,
            document_ids=document_ids,
            min_score=min_score,
            max_context_tokens=max_context_tokens,
            max_per_document=(
                self.max_per_document if max_per_document is None else max_per_document
            ),
            generate=generate,
            generator=generator,
        )

    def status(self, owner_id: str) -> KnowledgeStatus:
        owner = validate_owner_id(owner_id)
        stats = self.store.stats(owner)
        return KnowledgeStatus(
            owner_id=owner,
            document_count=stats["document_count"],
            chunk_count=stats["chunk_count"],
            embedding_model=self.embedder.model_id,
            embedding_dimension=self.embedder.dimension,
            embedding_backend=self.embedder.backend,
            storage_path=str(self.store.path),
            files_path=str(self.files.root),
        )

    def close(self) -> None:
        close = getattr(self.embedder, "close", None)
        if callable(close):
            close()
