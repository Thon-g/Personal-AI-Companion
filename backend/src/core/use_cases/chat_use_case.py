from typing import AsyncIterator, Sequence
from src.core.interfaces.llm import BaseLLMService
from src.domain.models.chat import ChatMessage, LLMResponse


class ChatUseCase:
    """Application use case orchestrating chat generation and streaming."""

    def __init__(self, llm_service: BaseLLMService):
        self._llm_service = llm_service

    async def execute(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        return await self._llm_service.generate(messages)

    async def execute_stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        async for chunk in self._llm_service.stream(messages):
            yield chunk
