from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Sequence
from src.domain.models.chat import ChatMessage, LLMResponse


class BaseLLMService(ABC):
    @abstractmethod
    async def generate(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        pass

    @abstractmethod
    def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        pass

    @abstractmethod
    def get_chat_model(self) -> Any:
        pass

    def build_error(self, action: str, exc: Exception) -> Exception:
        return exc