from langchain_ollama import ChatOllama
from src.infrastructure.llm.base import LangChainLLMService


class OllamaService(LangChainLLMService):
    """LLM service adapter for local Ollama models."""

    def __init__(self, base_url: str, model_name: str, temperature: float = 0.7):
        self._base_url = base_url.rstrip("/")
        model = ChatOllama(
            base_url=self._base_url,
            model=model_name,
            temperature=temperature,
            validate_model_on_init=False,
        )
        super().__init__(
            chat_model=model,
            model_name=model_name,
            provider_name="ollama",
            default_metadata={"base_url": self._base_url},
        )

    def build_error(self, action: str, exc: Exception) -> Exception:
        return ConnectionError(f"Ollama {action} error at {self._base_url}: {exc}")
