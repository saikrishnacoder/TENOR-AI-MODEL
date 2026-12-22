"""SQLite knowledge store: document metadata, chunks, vectors and an FTS5 index.

Vectors are stored as little-endian float32 BLOBs in the same database as the
chunks. Retrieval loads only the owner's rows, so another user's document can
never enter scoring or citations.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import struct
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from mie.core.exceptions import DocumentNotFoundError, KnowledgeStoreError
from mie.knowledge.schemas import ChunkRecord, DocumentRecord, utc_now
from mie.knowledge.text import tokenize

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    title TEXT NOT NULL,
    format TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    storage_name TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_owner ON documents(owner_id, created_at);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    owner_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    locator TEXT NOT NULL,
    heading TEXT,
    content_hash TEXT NOT NULL,
    embedding BLOB NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    UNIQUE(document_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_owner ON chunks(owner_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(owner_id, document_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    owner_id UNINDEXED,
    document_id UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""

_STORAGE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}\.[a-z0-9]{1,10}$")


def pack_embedding(vector: list[float]) -> bytes:
    if not vector:
        raise KnowledgeStoreError("Embedding vector is empty")
    for value in vector:
        if not math.isfinite(value):
            raise KnowledgeStoreError("Embedding vector contains a non-finite value")
    return struct.pack(f"<{len(vector)}f", *vector)


def unpack_embedding(blob: bytes, dimension: int | None = None) -> list[float]:
    element_size = struct.calcsize("<f")
    if dimension is None:
        dimension = len(blob) // element_size
    if dimension <= 0:
        raise KnowledgeStoreError("Stored embedding is empty")
    try:
        return list(struct.unpack(f"<{dimension}f", blob))
    except struct.error as exc:
        raise KnowledgeStoreError("Stored embedding does not match its declared dimension") from exc


class SQLiteKnowledgeStore:
    """Owner-scoped persistence for documents, chunks and embeddings."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            connection = sqlite3.connect(str(self.path), timeout=10.0)
        except sqlite3.Error as exc:
            raise KnowledgeStoreError(f"Knowledge database could not be opened: {exc}") from exc
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._lock, self._connect() as connection:
            try:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.executescript(_SCHEMA)
                connection.commit()
            except sqlite3.Error as exc:
                raise KnowledgeStoreError(
                    f"Knowledge database could not be initialised: {exc}"
                ) from exc

    @staticmethod
    def _document_from_row(row: sqlite3.Row) -> DocumentRecord:
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
            if not isinstance(metadata, dict):
                raise ValueError("metadata must be an object")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise KnowledgeStoreError(
                "Stored document metadata is corrupt", document_id=row["document_id"]
            ) from exc
        try:
            created_at = datetime.fromisoformat(row["created_at"])
            updated_at = datetime.fromisoformat(row["updated_at"])
        except ValueError as exc:
            raise KnowledgeStoreError(
                "Stored document timestamps are corrupt", document_id=row["document_id"]
            ) from exc
        return DocumentRecord(
            document_id=row["document_id"],
            owner_id=row["owner_id"],
            filename=row["filename"],
            title=row["title"],
            format=row["format"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            chunk_count=row["chunk_count"],
            embedding_model=row["embedding_model"],
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
            storage_name=row["storage_name"],
        )

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> ChunkRecord:
        try:
            embedding = unpack_embedding(row["embedding"], row["embedding_dim"])
        except KnowledgeStoreError as exc:
            raise KnowledgeStoreError(
                "Stored chunk embedding is corrupt", chunk_id=row["chunk_id"]
            ) from exc
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            owner_id=row["owner_id"],
            chunk_index=row["chunk_index"],
            text=row["text"],
            token_count=row["token_count"],
            char_count=row["char_count"],
            locator=row["locator"],
            heading=row["heading"],
            content_hash=row["content_hash"],
            embedding_model=row["embedding_model"],
            embedding_dim=row["embedding_dim"],
            embedding=embedding,
        )

    def _insert_chunks(self, connection: sqlite3.Connection, chunks: list[ChunkRecord]) -> None:
        rows: list[tuple[Any, ...]] = []
        fts_rows: list[tuple[str, str, str, str]] = []
        for chunk in chunks:
            blob = pack_embedding(chunk.embedding)
            if len(chunk.embedding) != chunk.embedding_dim:
                raise KnowledgeStoreError(
                    "Chunk embedding dimension does not match its vector", chunk_id=chunk.chunk_id
                )
            rows.append(
                (
                    chunk.chunk_id,
                    chunk.document_id,
                    chunk.owner_id,
                    chunk.chunk_index,
                    chunk.text,
                    chunk.token_count,
                    chunk.char_count,
                    chunk.locator,
                    chunk.heading,
                    chunk.content_hash,
                    blob,
                    chunk.embedding_dim,
                    chunk.embedding_model,
                )
            )
            fts_rows.append(
                (
                    chunk.chunk_id,
                    chunk.owner_id,
                    chunk.document_id,
                    " ".join(tokenize(chunk.text)),
                )
            )
        connection.executemany(
            """
            INSERT INTO chunks (
                chunk_id, document_id, owner_id, chunk_index, text, token_count,
                char_count, locator, heading, content_hash, embedding,
                embedding_dim, embedding_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        connection.executemany(
            "INSERT INTO chunks_fts (chunk_id, owner_id, document_id, text) VALUES (?, ?, ?, ?)",
            fts_rows,
        )

    def insert_document(self, record: DocumentRecord, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            raise KnowledgeStoreError("A document must have at least one chunk")
        if any(
            chunk.owner_id != record.owner_id or chunk.document_id != record.document_id
            for chunk in chunks
        ):
            raise KnowledgeStoreError("Chunk ownership does not match its document")
        metadata_json = json.dumps(record.metadata, ensure_ascii=False, sort_keys=True)
        with self._lock, self._connect() as connection:
            try:
                with connection:
                    connection.execute(
                        """
                        INSERT INTO documents (
                            document_id, owner_id, filename, title, format, size_bytes,
                            sha256, chunk_count, embedding_model, created_at, updated_at,
                            metadata_json, storage_name
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.document_id,
                            record.owner_id,
                            record.filename,
                            record.title,
                            record.format,
                            record.size_bytes,
                            record.sha256,
                            len(chunks),
                            record.embedding_model,
                            record.created_at.isoformat(),
                            record.updated_at.isoformat(),
                            metadata_json,
                            record.storage_name,
                        ),
                    )
                    self._insert_chunks(connection, chunks)
            except sqlite3.IntegrityError as exc:
                raise KnowledgeStoreError(
                    "Document or chunk already exists", document_id=record.document_id
                ) from exc
            except sqlite3.Error as exc:
                raise KnowledgeStoreError(
                    f"Document could not be stored: {exc}", document_id=record.document_id
                ) from exc

    def list_documents(self, owner_id: str) -> list[DocumentRecord]:
        with self._lock, self._connect() as connection:
            try:
                rows = connection.execute(
                    "SELECT * FROM documents WHERE owner_id = ? "
                    "ORDER BY created_at DESC, document_id",
                    (owner_id,),
                ).fetchall()
            except sqlite3.Error as exc:
                raise KnowledgeStoreError(f"Documents could not be listed: {exc}") from exc
        return [self._document_from_row(row) for row in rows]

    def get_document(self, owner_id: str, document_id: str) -> DocumentRecord:
        with self._lock, self._connect() as connection:
            try:
                row = connection.execute(
                    "SELECT * FROM documents WHERE owner_id = ? AND document_id = ?",
                    (owner_id, document_id),
                ).fetchone()
            except sqlite3.Error as exc:
                raise KnowledgeStoreError(f"Document could not be read: {exc}") from exc
        if row is None:
            raise DocumentNotFoundError("Document not found", document_id=document_id)
        return self._document_from_row(row)

    def list_chunks(
        self, owner_id: str, document_ids: list[str] | None = None
    ) -> list[ChunkRecord]:
        if document_ids is not None and not document_ids:
            return []
        query = "SELECT * FROM chunks WHERE owner_id = ?"
        params: list[Any] = [owner_id]
        if document_ids is not None:
            placeholders = ",".join("?" for _ in document_ids)
            query += f" AND document_id IN ({placeholders})"
            params.extend(document_ids)
        query += " ORDER BY document_id, chunk_index"
        with self._lock, self._connect() as connection:
            try:
                rows = connection.execute(query, params).fetchall()
            except sqlite3.Error as exc:
                raise KnowledgeStoreError(f"Chunks could not be listed: {exc}") from exc
        return [self._chunk_from_row(row) for row in rows]

    def lexical_scores(
        self,
        owner_id: str,
        match_query: str,
        *,
        limit: int = 200,
        document_ids: list[str] | None = None,
    ) -> dict[str, float]:
        """Raw BM25 relevance (higher is better) for owner-scoped matching chunks."""
        if not match_query.strip():
            return {}
        if document_ids is not None and not document_ids:
            return {}
        query = (
            "SELECT chunk_id, bm25(chunks_fts) AS rank FROM chunks_fts "
            "WHERE chunks_fts MATCH ? AND owner_id = ?"
        )
        params: list[Any] = [match_query, owner_id]
        if document_ids is not None:
            placeholders = ",".join("?" for _ in document_ids)
            query += f" AND document_id IN ({placeholders})"
            params.extend(document_ids)
        query += " ORDER BY rank LIMIT ?"
        params.append(limit)
        with self._lock, self._connect() as connection:
            try:
                rows = connection.execute(query, params).fetchall()
            except sqlite3.OperationalError as exc:
                raise KnowledgeStoreError(f"Lexical search failed: {exc}") from exc
        return {row["chunk_id"]: max(0.0, -float(row["rank"])) for row in rows}

    def replace_document_chunks(
        self,
        owner_id: str,
        document_id: str,
        *,
        title: str,
        sha256: str,
        size_bytes: int,
        chunks: list[ChunkRecord],
        embedding_model: str,
        metadata: dict[str, Any],
        storage_name: str | None = None,
        updated_at: datetime | None = None,
    ) -> DocumentRecord:
        if not chunks:
            raise KnowledgeStoreError("A document must have at least one chunk")
        if any(chunk.owner_id != owner_id or chunk.document_id != document_id for chunk in chunks):
            raise KnowledgeStoreError("Chunk ownership does not match its document")
        when = (updated_at or utc_now()).isoformat()
        metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        with self._lock, self._connect() as connection:
            try:
                with connection:
                    existing = connection.execute(
                        "SELECT storage_name FROM documents WHERE owner_id = ? AND document_id = ?",
                        (owner_id, document_id),
                    ).fetchone()
                    if existing is None:
                        raise DocumentNotFoundError("Document not found", document_id=document_id)
                    connection.execute(
                        "DELETE FROM chunks_fts WHERE owner_id = ? AND document_id = ?",
                        (owner_id, document_id),
                    )
                    connection.execute(
                        "DELETE FROM chunks WHERE owner_id = ? AND document_id = ?",
                        (owner_id, document_id),
                    )
                    connection.execute(
                        """
                        UPDATE documents SET
                            title = ?, sha256 = ?, size_bytes = ?, chunk_count = ?,
                            embedding_model = ?, updated_at = ?, metadata_json = ?,
                            storage_name = ?
                        WHERE owner_id = ? AND document_id = ?
                        """,
                        (
                            title,
                            sha256,
                            size_bytes,
                            len(chunks),
                            embedding_model,
                            when,
                            metadata_json,
                            storage_name or existing["storage_name"],
                            owner_id,
                            document_id,
                        ),
                    )
                    self._insert_chunks(connection, chunks)
            except DocumentNotFoundError:
                raise
            except sqlite3.Error as exc:
                raise KnowledgeStoreError(
                    f"Document could not be re-indexed: {exc}", document_id=document_id
                ) from exc
        return self.get_document(owner_id, document_id)

    def delete_document(self, owner_id: str, document_id: str) -> int:
        with self._lock, self._connect() as connection:
            try:
                with connection:
                    chunk_count = int(
                        connection.execute(
                            "SELECT COUNT(*) FROM chunks WHERE owner_id = ? AND document_id = ?",
                            (owner_id, document_id),
                        ).fetchone()[0]
                    )
                    connection.execute(
                        "DELETE FROM chunks_fts WHERE owner_id = ? AND document_id = ?",
                        (owner_id, document_id),
                    )
                    cursor = connection.execute(
                        "DELETE FROM documents WHERE owner_id = ? AND document_id = ?",
                        (owner_id, document_id),
                    )
                    if cursor.rowcount == 0:
                        raise DocumentNotFoundError("Document not found", document_id=document_id)
            except DocumentNotFoundError:
                raise
            except sqlite3.Error as exc:
                raise KnowledgeStoreError(
                    f"Document could not be deleted: {exc}", document_id=document_id
                ) from exc
        return chunk_count

    def stats(self, owner_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as connection:
            try:
                document_count = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM documents WHERE owner_id = ?", (owner_id,)
                    ).fetchone()[0]
                )
                chunk_rows = connection.execute(
                    "SELECT embedding_model, COUNT(*) AS total FROM chunks "
                    "WHERE owner_id = ? GROUP BY embedding_model",
                    (owner_id,),
                ).fetchall()
            except sqlite3.Error as exc:
                raise KnowledgeStoreError(f"Knowledge statistics failed: {exc}") from exc
        models = {row["embedding_model"]: int(row["total"]) for row in chunk_rows}
        return {
            "document_count": document_count,
            "chunk_count": sum(models.values()),
            "models": models,
        }


class LocalDocumentFileStore:
    """Stores uploaded source files under generated names for later re-indexing."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, storage_name: str) -> Path:
        if not _STORAGE_NAME_RE.fullmatch(storage_name):
            raise KnowledgeStoreError("Invalid stored document name", storage_name=storage_name)
        path = (self.root / storage_name).resolve()
        if path.parent != self.root:
            raise KnowledgeStoreError(
                "Stored document path escapes the store", storage_name=storage_name
            )
        return path

    def save(self, storage_name: str, data: bytes) -> None:
        path = self._path(storage_name)
        temp = path.with_name(f"{storage_name}.tmp")
        try:
            temp.write_bytes(data)
            temp.replace(path)
        except OSError as exc:
            with suppress(OSError):
                temp.unlink(missing_ok=True)
            raise KnowledgeStoreError(
                f"Document source could not be saved: {exc}", storage_name=storage_name
            ) from exc

    def load(self, storage_name: str) -> bytes:
        path = self._path(storage_name)
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise KnowledgeStoreError(
                "Stored source file is missing; re-upload the document to re-index",
                storage_name=storage_name,
            ) from exc
        except OSError as exc:
            raise KnowledgeStoreError(
                f"Stored source file could not be read: {exc}", storage_name=storage_name
            ) from exc

    def delete(self, storage_name: str) -> None:
        path = self._path(storage_name)
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise KnowledgeStoreError(
                f"Stored source file could not be deleted: {exc}", storage_name=storage_name
            ) from exc
