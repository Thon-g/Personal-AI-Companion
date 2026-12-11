import asyncio
import logging
from typing import Any

from src.agent.nodes.helpers import find_latest_human_message
from src.agent.state import AgentState
from src.core.interfaces.embeddings import BaseEmbeddingService
from src.core.interfaces.memory import BaseKnowledgeRepository, BaseMemoryRepository

logger = logging.getLogger(__name__)


class MemoryRecallNode:
    """LangGraph node recalling long-term memories and RAG knowledge before Judge."""

    def __init__(
        self,
        embedding_service: BaseEmbeddingService | None = None,
        memory_repository: BaseMemoryRepository | None = None,
        knowledge_repository: BaseKnowledgeRepository | None = None,
        top_k: int = 5,
        knowledge_top_k: int = 5,
        enabled: bool = True,
    ):
        self._embedding_service = embedding_service
        self._memory_repository = memory_repository
        self._knowledge_repository = knowledge_repository
        self._top_k = top_k
        self._knowledge_top_k = knowledge_top_k
        self._enabled = enabled

    async def __call__(self, state: AgentState) -> dict[str, Any]:
        if not self._enabled or self._embedding_service is None:
            return {"recalled_context": ""}
        if self._memory_repository is None and self._knowledge_repository is None:
            return {"recalled_context": ""}

        _idx, user_text = find_latest_human_message(state.get("messages", []))
        if not user_text:
            return {"recalled_context": ""}

        try:
            query_embedding = await self._embedding_service.embed_text(user_text)
        except Exception as exc:
            logger.warning("Recall embedding skipped due to error: %s", exc)
            return {"recalled_context": ""}

        memory_results = []
        knowledge_results = []

        async def _fetch_memories():
            if self._memory_repository is None:
                return []
            return await self._memory_repository.search_memories(
                query_embedding=query_embedding,
                thread_id=state.get("thread_id") or None,
                top_k=self._top_k,
            )

        async def _fetch_knowledge():
            if self._knowledge_repository is None or self._knowledge_top_k <= 0:
                return []
            return await self._knowledge_repository.search_chunks(
                query_embedding=query_embedding,
                top_k=self._knowledge_top_k,
            )

        mem_res, know_res = await asyncio.gather(
            _fetch_memories(),
            _fetch_knowledge(),
            return_exceptions=True,
        )
        if isinstance(mem_res, Exception):
            logger.warning("Memory recall failed: %s", mem_res)
        else:
            memory_results = mem_res

        if isinstance(know_res, Exception):
            logger.warning("Knowledge recall failed: %s", know_res)
        else:
            knowledge_results = know_res

        sections: list[str] = []
        memory_lines = [
            f"- {item.entry.content.strip()}"
            for item in memory_results
            if item.entry.content.strip()
        ]
        if memory_lines:
            sections.append("[Ky uc hoi thoai]\n" + "\n".join(memory_lines))

        knowledge_lines = [
            f"- [{item.filename}] {item.chunk.content.strip()}"
            for item in knowledge_results
            if item.chunk.content.strip()
        ]
        if knowledge_lines:
            sections.append("[Tai lieu kien thuc]\n" + "\n".join(knowledge_lines))

        return {"recalled_context": "\n\n".join(sections)}
