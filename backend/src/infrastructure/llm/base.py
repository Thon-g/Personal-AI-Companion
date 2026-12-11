import logging
from typing import Any, AsyncIterator, Sequence
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from src.core.interfaces.llm import BaseLLMService
from src.domain.models.chat import ChatMessage, ChatRole, LLMResponse

logger = logging.getLogger(__name__)

_ROLE_MESSAGE_MAP: dict[ChatRole, type[BaseMessage]] = {
    ChatRole.SYSTEM: SystemMessage,
    ChatRole.USER: HumanMessage,
    ChatRole.ASSISTANT: AIMessage,
}


class LangChainLLMService(BaseLLMService):
    """Shared base implementation for LangChain-backed chat model services."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        model_name: str,
        provider_name: str,
        default_metadata: dict[str, Any] | None = None,
    ):
        self._model = chat_model
        self._model_name = model_name
        self._provider_name = provider_name
        self._default_metadata = default_metadata or {}

    def _to_langchain_messages(self, messages: Sequence[ChatMessage]) -> list[BaseMessage]:
        return [
            _ROLE_MESSAGE_MAP.get(msg.role, HumanMessage)(content=msg.content)
            for msg in messages
        ]

    def build_error(self, action: str, exc: Exception) -> Exception:
        return RuntimeError(f"{self._provider_name} {action} error: {exc}")

    async def generate(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        lc_messages = self._to_langchain_messages(messages)
        try:
            response = await self._model.ainvoke(lc_messages)
        except Exception as exc:
            logger.error("%s generate error: %s", self._provider_name, exc)
            raise self.build_error("generate", exc) from exc

        content = response.content if isinstance(response.content, str) else str(response.content)
        metadata = dict(self._default_metadata)
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            metadata["usage"] = usage

        return LLMResponse(
            content=content,
            model=self._model_name,
            provider=self._provider_name,
            metadata=metadata,
        )

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        lc_messages = self._to_langchain_messages(messages)
        try:
            async for chunk in self._model.astream(lc_messages):
                if chunk.content:
                    yield str(chunk.content)
        except Exception as exc:
            logger.error("%s stream error: %s", self._provider_name, exc)
            raise self.build_error("stream", exc) from exc

    def get_chat_model(self) -> BaseChatModel:
        return self._model
