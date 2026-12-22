"""Knowledge routes: upload, document management, retrieval and grounded answers."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile

from mie.core.exceptions import DocumentTooLargeError
from mie.inference.types import GenerationOptions
from mie.knowledge.manager import KnowledgeManager
from mie.knowledge.schemas import (
    AskRequest,
    DeleteResult,
    DocumentListResponse,
    DocumentRecord,
    IngestResult,
    KnowledgeStatus,
    RAGAnswer,
    ReindexResult,
    RetrieveRequest,
    SearchResult,
    validate_owner_id,
)

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])


def _manager(request: Request) -> KnowledgeManager:
    return request.app.state.knowledge


def _owner(value: str) -> str:
    try:
        return validate_owner_id(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/documents", response_model=IngestResult, status_code=201)
async def upload_document(
    request: Request,
    owner_id: Annotated[str, Form(...)],
    file: Annotated[UploadFile, File(...)],
) -> IngestResult:
    manager = _manager(request)
    data = await file.read(manager.max_upload_bytes + 1)
    if len(data) > manager.max_upload_bytes:
        raise DocumentTooLargeError(
            f"Document is larger than the {manager.max_upload_bytes}-byte upload limit",
            filename=file.filename or "",
            size_bytes=len(data),
            max_bytes=manager.max_upload_bytes,
        )
    try:
        return manager.ingest(owner_id, file.filename or "", data, content_type=file.content_type)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(request: Request, owner_id: str = Query(...)) -> DocumentListResponse:
    documents = _manager(request).list_documents(_owner(owner_id))
    return DocumentListResponse(count=len(documents), documents=documents)


@router.get("/documents/{document_id}", response_model=DocumentRecord)
def get_document(document_id: str, request: Request, owner_id: str = Query(...)) -> DocumentRecord:
    return _manager(request).get_document(_owner(owner_id), document_id)


@router.delete("/documents/{document_id}", response_model=DeleteResult)
def delete_document(document_id: str, request: Request, owner_id: str = Query(...)) -> DeleteResult:
    return _manager(request).delete_document(_owner(owner_id), document_id)


@router.post("/documents/{document_id}/reindex", response_model=ReindexResult)
def reindex_document(
    document_id: str, request: Request, owner_id: str = Query(...)
) -> ReindexResult:
    return _manager(request).reindex_document(_owner(owner_id), document_id)


@router.post("/retrieve", response_model=SearchResult)
def retrieve(body: RetrieveRequest, request: Request) -> SearchResult:
    return _manager(request).retrieve(
        body.owner_id,
        body.query,
        limit=body.limit,
        document_ids=body.document_ids,
        min_score=body.min_score,
        max_context_tokens=body.max_context_tokens,
        max_per_document=body.max_per_document,
    )


@router.post("/ask", response_model=RAGAnswer)
def ask(body: AskRequest, request: Request) -> RAGAnswer:
    generator = None
    if body.generate:
        engine = getattr(request.app.state, "engine", None)
        if engine is not None:
            options = GenerationOptions(
                max_tokens=body.max_tokens,
                temperature=body.temperature,
                top_p=body.top_p,
            )

            def generate(prompt: str, system_prompt: str):
                return engine.generate(prompt, options, system_prompt=system_prompt)

            generator = generate

    return _manager(request).answer(
        body.owner_id,
        body.query,
        limit=body.limit,
        document_ids=body.document_ids,
        min_score=body.min_score,
        max_context_tokens=body.max_context_tokens,
        max_per_document=body.max_per_document,
        generate=body.generate,
        generator=generator,
    )


@router.get("/status", response_model=KnowledgeStatus)
def knowledge_status(request: Request, owner_id: str = Query(...)) -> KnowledgeStatus:
    return _manager(request).status(_owner(owner_id))
