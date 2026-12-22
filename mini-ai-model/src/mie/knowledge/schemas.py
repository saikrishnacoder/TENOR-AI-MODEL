"""Typed models for documents, chunks, retrieval hits and grounded answers."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mie.core.exceptions import UnsupportedDocumentFormatError

DocumentFormat = Literal["pdf", "txt", "markdown", "docx", "csv"]
ConclusionStatus = Literal["not_generated", "generated", "unavailable", "no_sources"]
AnswerKind = Literal["no_sources", "retrieved_facts_only", "retrieved_facts_and_model_conclusion"]

SUPPORTED_FORMATS: dict[str, DocumentFormat] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "markdown",
    ".markdown": "markdown",
    ".docx": "docx",
    ".csv": "csv",
}
SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(SUPPORTED_FORMATS)
MAX_OWNER_LENGTH = 128
MAX_FILENAME_LENGTH = 255
MAX_QUERY_CHARS = 4000


def utc_now() -> datetime:
    return datetime.now(UTC)


def validate_owner_id(value: str) -> str:
    owner = value.strip()
    if not owner:
        raise ValueError("owner_id must not be empty")
    if len(owner) > MAX_OWNER_LENGTH:
        raise ValueError(f"owner_id must be at most {MAX_OWNER_LENGTH} characters")
    if any(ord(ch) < 32 or ch == "\x7f" for ch in owner):
        raise ValueError("owner_id must not contain control characters")
    return owner


def sanitize_filename(value: str) -> str:
    """Keep only the base filename; never let a client path reach the filesystem."""
    if not isinstance(value, str):
        raise ValueError("filename must be a string")
    name = value.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if ord(ch) >= 32 and ch != "\x7f").strip()
    if not name or name in {".", ".."}:
        raise ValueError("filename must not be empty")
    if len(name) > MAX_FILENAME_LENGTH:
        raise ValueError(f"filename must be at most {MAX_FILENAME_LENGTH} characters")
    return name


def detect_format(filename: str) -> DocumentFormat:
    suffix = PurePosixPath(filename).suffix.lower()
    fmt = SUPPORTED_FORMATS.get(suffix)
    if fmt is None:
        raise UnsupportedDocumentFormatError(
            f"Unsupported document format {suffix or '(none)'}; "
            f"supported: {', '.join(SUPPORTED_EXTENSIONS)}",
            filename=filename,
            extension=suffix,
        )
    return fmt


class ExtractedSegment(BaseModel):
    """One structural unit of extracted text (page, section, table or row group)."""

    text: str
    locator: str
    heading: str | None = None
    page_number: int | None = None
    row_start: int | None = None
    row_end: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractedDocument(BaseModel):
    format: DocumentFormat
    title: str
    segments: list[ExtractedSegment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class ChunkDraft(BaseModel):
    chunk_index: int = Field(ge=0)
    text: str
    token_count: int = Field(ge=1)
    char_count: int = Field(ge=1)
    locator: str
    heading: str | None = None
    content_hash: str


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    owner_id: str
    filename: str
    title: str
    format: DocumentFormat
    size_bytes: int = Field(ge=0)
    sha256: str
    chunk_count: int = Field(ge=0)
    embedding_model: str
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)
    storage_name: str = Field(default="", exclude=True, repr=False)


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    owner_id: str
    chunk_index: int = Field(ge=0)
    text: str
    token_count: int = Field(ge=1)
    char_count: int = Field(ge=1)
    locator: str
    heading: str | None = None
    content_hash: str
    embedding_model: str
    embedding_dim: int = Field(ge=1)
    embedding: list[float] = Field(exclude=True, repr=False)


class IngestResult(BaseModel):
    document: DocumentRecord
    chunks_created: int = Field(ge=0)
    characters: int = Field(ge=0)
    tokens: int = Field(ge=0)
    duration_ms: float = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)


class SearchHit(BaseModel):
    source_id: str = ""
    document_id: str
    filename: str
    title: str
    chunk_id: str
    chunk_index: int = Field(ge=0)
    text: str
    locator: str
    heading: str | None = None
    score: float
    vector_score: float
    lexical_score: float
    matched_terms: list[str] = Field(default_factory=list)
    explanation: str = ""


class SearchResult(BaseModel):
    owner_id: str
    query: str
    found: bool
    hits: list[SearchHit] = Field(default_factory=list)
    candidate_count: int = Field(ge=0)
    note: str
    context_text: str = ""
    elapsed_ms: float = Field(ge=0)
    embedding_model: str


class RetrievedFact(BaseModel):
    """A verbatim passage retrieved from a user's document; never model-written."""

    source_id: str
    document_id: str
    filename: str
    locator: str
    passage: str
    score: float


class Citation(BaseModel):
    source_id: str
    document_id: str
    filename: str
    title: str
    chunk_id: str
    locator: str
    passage: str
    score: float


class RAGAnswer(BaseModel):
    """Grounded response: retrieved facts and any model conclusion stay separate."""

    owner_id: str
    query: str
    found: bool
    answer_kind: AnswerKind
    conclusion_status: ConclusionStatus
    model_generated: bool
    model_answer: str | None = None
    retrieved_facts: list[RetrievedFact] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    cited_source_ids: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    citation_warnings: list[str] = Field(default_factory=list)
    retrieval: SearchResult | None = None
    note: str
    generation_error: str | None = None
    generation_model_id: str | None = None
    prompt_version: str
    trace_id: str
    elapsed_ms: float = Field(ge=0)
    retrieval_elapsed_ms: float = Field(ge=0)
    generation_elapsed_ms: float = Field(ge=0)
    generation_stats: dict[str, Any] | None = None


class DeleteResult(BaseModel):
    document_id: str
    deleted: bool
    chunks_deleted: int = Field(ge=0)


class ReindexResult(BaseModel):
    document: DocumentRecord
    chunks_created: int = Field(ge=0)
    characters: int = Field(ge=0)
    tokens: int = Field(ge=0)
    duration_ms: float = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)


class KnowledgeStatus(BaseModel):
    owner_id: str
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    embedding_model: str
    embedding_dimension: int = Field(ge=1)
    embedding_backend: str
    storage_path: str
    files_path: str


class DocumentListResponse(BaseModel):
    count: int = Field(ge=0)
    documents: list[DocumentRecord] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    owner_id: str
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    limit: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    max_context_tokens: int | None = Field(default=None, ge=32, le=32_768)
    max_per_document: int = Field(default=3, ge=1, le=20)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("query")
    @classmethod
    def _query(cls, value: str) -> str:
        query = value.strip()
        if not query:
            raise ValueError("query must not be empty")
        return query


class AskRequest(RetrieveRequest):
    generate: bool = True
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
