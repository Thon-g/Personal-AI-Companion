from abc import ABC, abstractmethod
from typing import Any, Sequence
from src.domain.models.memory import (
    KnowledgeChunk,
    KnowledgeDocument,
    KnowledgeSearchResult,
    MemoryEntry,
    MemorySearchResult,
)


class BaseMemoryRepository(ABC):
    """Contract for long-term conversational memory storage and semantic recall."""

    @abstractmethod
    async def save_memory(
        self,
        entry: MemoryEntry,
        embedding: Sequence[float],
    ) -> MemoryEntry:
        pass

    @abstractmethod
    async def search_memories(
        self,
        query_embedding: Sequence[float],
        thread_id: str | None = None,
        top_k: int = 5,
    ) -> list[MemorySearchResult]:
        pass

    @abstractmethod
    async def delete_memories_by_thread(self, thread_id: str) -> int:
        pass


class BaseKnowledgeRepository(ABC):
    """Contract for knowledge document ingestion and semantic chunk search."""

    @abstractmethod
    async def save_document(
        self,
        document: KnowledgeDocument,
        chunks: Sequence[KnowledgeChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> KnowledgeDocument:
        pass

    @abstractmethod
    async def search_chunks(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[KnowledgeSearchResult]:
        pass

    @abstractmethod
    async def list_documents(self) -> list[KnowledgeDocument]:
        pass

    @abstractmethod
    async def delete_document(self, document_id: str) -> bool:
        pass


class BaseCheckpointerProvider(ABC):
    """Contract providing lifecycle-managed graph checkpointer instances."""

    @abstractmethod
    async def setup(self) -> None:
        pass

    @abstractmethod
    def get_saver(self) -> Any:
        pass

    @abstractmethod
    async def close(self) -> None:
        pass


class BaseDocumentExtractor(ABC):
    """Contract for extracting plain text from uploaded document bytes."""

    @abstractmethod
    def extract_text(
        self,
        filename: str,
        content: bytes,
        content_type: str = "",
    ) -> str:
        pass
