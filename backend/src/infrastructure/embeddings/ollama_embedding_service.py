import logging
from typing import Sequence
from langchain_ollama import OllamaEmbeddings

from src.core.interfaces.embeddings import BaseEmbeddingService

logger = logging.getLogger(__name__)


class OllamaEmbeddingService(BaseEmbeddingService):
    """Embedding service adapter backed by local Ollama embedding models."""

    def __init__(self, base_url: str, model_name: str):
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._embeddings = OllamaEmbeddings(
            model=model_name,
            base_url=self._base_url,
        )

    async def embed_text(self, text: str) -> list[float]:
        try:
            return await self._embeddings.aembed_query(text)
        except Exception as exc:
            logger.error("Ollama embed_text error: %s", exc)
            raise ConnectionError(
                f"Ollama embed_text error at {self._base_url}: {exc}"
            ) from exc

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            return await self._embeddings.aembed_documents(list(texts))
        except Exception as exc:
            logger.error("Ollama embed_documents error: %s", exc)
            raise ConnectionError(
                f"Ollama embed_documents error at {self._base_url}: {exc}"
            ) from exc
