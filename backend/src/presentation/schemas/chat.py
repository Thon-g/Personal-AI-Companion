from typing import Any
from pydantic import BaseModel, Field
from src.domain.models.chat import ChatMessage


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)


class ChatResponse(BaseModel):
    content: str
    model: str
    provider: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderStatusResponse(BaseModel):
    provider: str
    model: str
    status: str
