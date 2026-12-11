from uuid import UUID, uuid4

from src.core.interfaces.embeddings import BaseEmbeddingService
from src.core.interfaces.memory import BaseDocumentExtractor, BaseKnowledgeRepository
from src.domain.models.memory import (
    KnowledgeChunk,
    KnowledgeDocument,
    KnowledgeSearchResult,
)


def split_text_chunks(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping character chunks respecting natural boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    safe_overlap = max(0, min(chunk_overlap, chunk_size - 1))
    chunks: list[str] = []
    start = 0
    total_len = len(normalized)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            boundary = max(
                normalized.rfind("\n\n", start, end),
                normalized.rfind("\n", start, end),
                normalized.rfind(". ", start, end),
                normalized.rfind(" ", start, end),
            )
            if boundary > start + chunk_size // 3:
                end = boundary + (1 if normalized[boundary] == "." else 0)

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break
        next_start = max(end - safe_overlap, start + 1)
        if next_start > 0 and not normalized[next_start - 1].isspace():
            space_idx = normalized.find(" ", next_start, end)
            if space_idx != -1:
                next_start = space_idx + 1
        start = next_start

    return chunks


class KnowledgeUseCase:
    """Application use case for knowledge ingestion, semantic search, and deletion."""

    def __init__(
        self,
        embedding_service: BaseEmbeddingService,
        knowledge_repository: BaseKnowledgeRepository,
        document_extractor: BaseDocumentExtractor,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        default_top_k: int = 5,
    ):
        self._embedding_service = embedding_service
        self._knowledge_repository = knowledge_repository
        self._document_extractor = document_extractor
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._default_top_k = default_top_k

    async def ingest_bytes(
        self,
        filename: str,
        content: bytes,
        content_type: str = "text/plain",
    ) -> KnowledgeDocument:
        clean_name = filename.strip()
        if not clean_name:
            raise ValueError("filename must not be blank")

        text = self._document_extractor.extract_text(
            filename=clean_name,
            content=content,
            content_type=content_type,
        )
        pieces = split_text_chunks(
            text,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )
        if not pieces:
            raise ValueError("No text chunks produced from document")

        doc_id = str(uuid4())
        embeddings = await self._embedding_service.embed_documents(pieces)
        chunks = [
            KnowledgeChunk(
                document_id=doc_id,
                chunk_index=idx,
                content=piece,
                metadata={"filename": clean_name},
            )
            for idx, piece in enumerate(pieces)
        ]
        document = KnowledgeDocument(
            id=doc_id,
            filename=clean_name,
            content_type=content_type or "application/octet-stream",
            chunk_count=len(chunks),
        )
        return await self._knowledge_repository.save_document(
            document=document,
            chunks=chunks,
            embeddings=embeddings,
        )

    async def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[KnowledgeSearchResult]:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query must not be blank")
        resolved_top_k = top_k if top_k is not None else self._default_top_k
        query_embedding = await self._embedding_service.embed_text(clean_query)
        return await self._knowledge_repository.search_chunks(
            query_embedding=query_embedding,
            top_k=resolved_top_k,
        )

    async def list_documents(self) -> list[KnowledgeDocument]:
        return await self._knowledge_repository.list_documents()

    async def delete_document(self, document_id: str) -> bool:
        try:
            UUID(document_id)
        except ValueError as exc:
            raise ValueError("document_id must be a valid UUID") from exc
        return await self._knowledge_repository.delete_document(document_id)
