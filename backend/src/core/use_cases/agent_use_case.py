from typing import AsyncIterator, Sequence
from src.core.interfaces.agent import BaseAgentService
from src.domain.models.chat import ChatMessage
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    AgentResponse,
    AgentStreamEvent,
    clamp_affection_points,
)


class AgentUseCase:
    """Application use case orchestrating stateful personal assistant turns."""

    def __init__(
        self,
        agent_service: BaseAgentService,
        affection_config: AffectionPolicyConfig | None = None,
    ):
        self._agent_service = agent_service
        self._affection_config = affection_config

    def _validate_inputs(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str,
        affection_points: int | None,
    ) -> tuple[str, int | None]:
        if not messages:
            raise ValueError("messages must not be empty")
        normalized_thread_id = thread_id.strip()
        if not normalized_thread_id:
            raise ValueError("thread_id must not be blank")
        resolved_affection = (
            clamp_affection_points(affection_points, self._affection_config)
            if affection_points is not None
            else None
        )
        return normalized_thread_id, resolved_affection

    async def execute(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str = "default",
        affection_points: int | None = None,
    ) -> AgentResponse:
        normalized_thread_id, clamped_affection = self._validate_inputs(
            messages, thread_id, affection_points
        )
        return await self._agent_service.run(
            messages=messages,
            thread_id=normalized_thread_id,
            affection_points=clamped_affection,
        )

    async def execute_stream(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str = "default",
        affection_points: int | None = None,
    ) -> AsyncIterator[AgentStreamEvent]:
        normalized_thread_id, clamped_affection = self._validate_inputs(
            messages, thread_id, affection_points
        )
        async for event in self._agent_service.stream(
            messages=messages,
            thread_id=normalized_thread_id,
            affection_points=clamped_affection,
        ):
            yield event

    async def reset_thread(self, thread_id: str) -> None:
        normalized_thread_id = thread_id.strip()
        if not normalized_thread_id:
            raise ValueError("thread_id must not be blank")
        await self._agent_service.reset_thread(normalized_thread_id)
