from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ChatSessionStatus(str, Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    CLOSED = "closed"


class ChatMessageSender(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatSessionSummary(BaseModel):
    session_id: str
    profile_id: str = "local"
    title: str
    status: ChatSessionStatus = ChatSessionStatus.ACTIVE
    last_mood: str = "neutral"
    affection_points: int = 50
    message_count: int = 0
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


class ChatMessageMetadata(BaseModel):
    assistant_mood: str = "neutral"
    user_emotion: str = "neutral"
    emotion_intensity: float = 0.5
    affection_delta: int = 0
    affection_points: int = 50
    relationship_tier: str = "neutral"
    animation: str = ""
    tools_used: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    source: Literal["text", "voice"] = "text"
    provider: str = ""
    model: str = ""


class StoredChatMessage(BaseModel):
    id: int | str
    session_id: str
    sender_type: ChatMessageSender
    content: str
    metadata: ChatMessageMetadata = Field(default_factory=ChatMessageMetadata)
    created_at: datetime = Field(default_factory=_utc_now)


class PaginatedChatMessages(BaseModel):
    session_id: str
    messages: list[StoredChatMessage] = Field(default_factory=list)
    page: int = 1
    limit: int = 30
    total_count: int = 0
    has_more: bool = False
