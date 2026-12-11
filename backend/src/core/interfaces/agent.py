from abc import ABC, abstractmethod
from typing import AsyncIterator, Sequence
from src.domain.models.chat import ChatMessage
from src.domain.models.assistant import AgentResponse, AgentStreamEvent


class BaseAgentService(ABC):
    """Contract for stateful personal assistant agent orchestration."""

    @abstractmethod
    async def run(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str = "default",
        affection_points: int | None = None,
    ) -> AgentResponse:
        pass

    @abstractmethod
    def stream(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str = "default",
        affection_points: int | None = None,
    ) -> AsyncIterator[AgentStreamEvent]:
        pass

    async def reset_thread(self, thread_id: str) -> None:
        return None
