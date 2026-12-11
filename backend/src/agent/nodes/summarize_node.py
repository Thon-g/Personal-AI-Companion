import logging
from typing import Any

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage, ToolMessage

from src.agent.nodes.helpers import extract_message_text, message_role_label
from src.agent.state import AgentState
from src.core.interfaces.embeddings import BaseEmbeddingService
from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.llm import BaseLLMService
from src.core.interfaces.memory import BaseMemoryRepository
from src.domain.models.memory import MemoryEntry

logger = logging.getLogger(__name__)

_SUMMARIZE_PROMPT = (
    "Tom tat ngan gon cac thong tin quan trong, so thich, su kien va ngu canh "
    "cua nguoi dung tu doan hoi thoai duoi day thanh 1 doan ngan khong qua 4 cau. "
    "Chi giu thong tin co gia tri ghi nho lau dai."
)


class SummarizeNode:
    """LangGraph node compressing older messages into long-term vector memory."""

    def __init__(
        self,
        llm_service: BaseLLMService,
        embedding_service: BaseEmbeddingService | None = None,
        memory_repository: BaseMemoryRepository | None = None,
        judge_service: BaseJudgeService | None = None,
        message_threshold: int = 12,
        keep_recent_messages: int = 4,
        enabled: bool = True,
    ):
        self._llm_service = llm_service
        self._embedding_service = embedding_service
        self._memory_repository = memory_repository
        self._judge_service = judge_service
        self._message_threshold = max(2, int(message_threshold))
        self._keep_recent_messages = max(2, int(keep_recent_messages))
        self._enabled = enabled

    def should_summarize(self, state: AgentState) -> bool:
        if (
            not self._enabled
            or self._embedding_service is None
            or self._memory_repository is None
        ):
            return False
        messages = state.get("messages", [])
        return (
            len(messages) >= self._message_threshold
            and len(messages) > self._keep_recent_messages
        )

    async def __call__(self, state: AgentState) -> dict[str, Any]:
        if not self.should_summarize(state):
            return {}

        messages = state.get("messages", [])
        cut_index = len(messages) - self._keep_recent_messages
        while cut_index > 0 and (
            isinstance(messages[cut_index], ToolMessage)
            or bool(getattr(messages[cut_index - 1], "tool_calls", None))
        ):
            cut_index -= 1
        if cut_index <= 0:
            return {}

        to_summarize = [
            msg
            for msg in messages[:cut_index]
            if not isinstance(msg, SystemMessage)
        ]
        if not to_summarize:
            return {}

        transcript_lines = []
        for msg in to_summarize:
            text = extract_message_text(msg.content).strip()
            if text:
                clipped = text[:500] if isinstance(msg, ToolMessage) else text
                transcript_lines.append(f"{message_role_label(msg)}: {clipped}")

        if not transcript_lines:
            return {}

        transcript = "\n".join(transcript_lines)
        try:
            chat_model = self._llm_service.get_chat_model()
            summary_msg = await chat_model.ainvoke(
                [
                    SystemMessage(content=_SUMMARIZE_PROMPT),
                    HumanMessage(content=transcript),
                ]
            )
            summary_text = extract_message_text(summary_msg.content).strip()
            if not summary_text:
                return {}

            importance = (
                await self._judge_service.score_importance(summary_text)
                if self._judge_service is not None
                else 0.5
            )
            embedding = await self._embedding_service.embed_text(summary_text)
            thread_id = state.get("thread_id") or "default"
            await self._memory_repository.save_memory(
                MemoryEntry(
                    thread_id=thread_id,
                    content=summary_text,
                    importance=importance,
                    metadata={"summarized_messages": len(to_summarize)},
                ),
                embedding=embedding,
            )
        except Exception as exc:
            logger.warning("SummarizeNode failed; keeping existing messages: %s", exc)
            return {}

        removals = [
            RemoveMessage(id=msg.id)
            for msg in to_summarize
            if getattr(msg, "id", None)
        ]
        return {"messages": removals} if removals else {}
