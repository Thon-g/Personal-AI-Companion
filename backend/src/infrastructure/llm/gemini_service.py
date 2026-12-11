from langchain_google_genai import ChatGoogleGenerativeAI
from src.infrastructure.llm.base import LangChainLLMService


class GeminiService(LangChainLLMService):
    """LLM service adapter for Google Gemini API."""

    def __init__(self, api_key: str, model_name: str, temperature: float = 0.7):
        if not api_key:
            raise ValueError("GEMINI_API_KEY must not be empty")

        model = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            max_retries=1,
        )
        super().__init__(
            chat_model=model,
            model_name=model_name,
            provider_name="gemini",
        )
