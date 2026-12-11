from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from src.core.use_cases.knowledge_use_case import KnowledgeUseCase
from src.di.container import get_knowledge_use_case
from src.presentation.schemas.knowledge import (
    KnowledgeDeleteResponse,
    KnowledgeDocumentResponse,
    KnowledgeSearchResultResponse,
)

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


@router.post("/upload", response_model=KnowledgeDocumentResponse)
async def upload_knowledge_document(
    file: UploadFile = File(...),
    use_case: KnowledgeUseCase = Depends(get_knowledge_use_case),
) -> KnowledgeDocumentResponse:
    content = await file.read()
    try:
        doc = await use_case.ingest_bytes(
            filename=file.filename or "",
            content=content,
            content_type=file.content_type or "application/octet-stream",
        )
    except ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return KnowledgeDocumentResponse(
        id=doc.id,
        filename=doc.filename,
        content_type=doc.content_type,
        chunk_count=doc.chunk_count,
        metadata=doc.metadata,
        created_at=doc.created_at,
    )


@router.get("/", response_model=list[KnowledgeDocumentResponse])
async def list_knowledge_documents(
    use_case: KnowledgeUseCase = Depends(get_knowledge_use_case),
) -> list[KnowledgeDocumentResponse]:
    docs = await use_case.list_documents()
    return [
        KnowledgeDocumentResponse(
            id=doc.id,
            filename=doc.filename,
            content_type=doc.content_type,
            chunk_count=doc.chunk_count,
            metadata=doc.metadata,
            created_at=doc.created_at,
        )
        for doc in docs
    ]


@router.get("/search", response_model=list[KnowledgeSearchResultResponse])
async def search_knowledge(
    query: str = Query(..., min_length=1),
    top_k: int | None = Query(default=None, ge=1, le=50),
    use_case: KnowledgeUseCase = Depends(get_knowledge_use_case),
) -> list[KnowledgeSearchResultResponse]:
    try:
        results = await use_case.search(query=query, top_k=top_k)
    except ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return [
        KnowledgeSearchResultResponse(
            document_id=item.chunk.document_id,
            filename=item.filename,
            chunk_index=item.chunk.chunk_index,
            content=item.chunk.content,
            score=item.score,
        )
        for item in results
    ]


@router.delete("/{document_id}", response_model=KnowledgeDeleteResponse)
async def delete_knowledge_document(
    document_id: str,
    use_case: KnowledgeUseCase = Depends(get_knowledge_use_case),
) -> KnowledgeDeleteResponse:
    try:
        deleted = await use_case.delete_document(document_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document not found: {document_id}",
        )
    return KnowledgeDeleteResponse(deleted=True, document_id=document_id)
