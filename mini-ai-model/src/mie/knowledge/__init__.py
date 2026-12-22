"""MIE Knowledge and Retrieval-Augmented Generation Engine."""

from mie.knowledge.embeddings import (
    Embedder,
    HashingEmbedder,
    LlamaCppEmbedder,
    build_embedder,
)
from mie.knowledge.extractors import extract_document, supported_formats
from mie.knowledge.manager import KnowledgeManager
from mie.knowledge.metrics import (
    JudgedQuery,
    QueryScore,
    RetrievalEvaluationReport,
    evaluate_retriever,
)
from mie.knowledge.schemas import (
    AskRequest,
    ChunkDraft,
    ChunkRecord,
    Citation,
    DeleteResult,
    DocumentListResponse,
    DocumentRecord,
    ExtractedDocument,
    ExtractedSegment,
    IngestResult,
    KnowledgeStatus,
    RAGAnswer,
    ReindexResult,
    RetrievedFact,
    RetrieveRequest,
    SearchHit,
    SearchResult,
)
from mie.knowledge.store import LocalDocumentFileStore, SQLiteKnowledgeStore

__all__ = [
    "AskRequest",
    "ChunkDraft",
    "ChunkRecord",
    "Citation",
    "DeleteResult",
    "DocumentListResponse",
    "DocumentRecord",
    "Embedder",
    "ExtractedDocument",
    "ExtractedSegment",
    "HashingEmbedder",
    "IngestResult",
    "JudgedQuery",
    "KnowledgeManager",
    "KnowledgeStatus",
    "LlamaCppEmbedder",
    "LocalDocumentFileStore",
    "QueryScore",
    "RAGAnswer",
    "ReindexResult",
    "RetrievalEvaluationReport",
    "RetrievedFact",
    "RetrieveRequest",
    "SQLiteKnowledgeStore",
    "SearchHit",
    "SearchResult",
    "build_embedder",
    "evaluate_retriever",
    "extract_document",
    "supported_formats",
]
