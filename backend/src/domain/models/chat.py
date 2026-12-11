from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class ChatRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    role: ChatRole
    content: str = Field(..., min_length=1)


class LLMResponse(BaseModel):
    content: str
    model: str
    provider: str
    metadata: dict[str, Any] = Field(default_factory=dict)
