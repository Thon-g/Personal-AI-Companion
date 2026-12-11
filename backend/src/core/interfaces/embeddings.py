from abc import ABC, abstractmethod
from typing import Sequence


class BaseEmbeddingService(ABC):
    """Contract for generating dense vector embeddings from text."""

    @abstractmethod
    async def embed_text(self, text: str) -> list[float]:
        pass

    @abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        pass
