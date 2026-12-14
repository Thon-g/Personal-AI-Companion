from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field

from src.domain.models.chat_session import ChatMessageSender, ChatSessionStatus


class CreateChatSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class UpdateChatSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    status: ChatSessionStatus | None = None


class MigrateGuestMessageItem(BaseModel):
    sender_type: ChatMessageSender
    content: str = Field(..., min_length=1)


class MigrateGuestMessagesRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    messages: list[MigrateGuestMessageItem] = Field(..., min_length=1)


class ChatSessionSummaryResponse(BaseModel):
    session_id: str
    profile_id: str = "local"
    title: str
    status: ChatSessionStatus
    last_mood: str
    affection_points: int
    message_count: int
    created_at: datetime
    updated_at: datetime


class ChatMessageMetadataSchema(BaseModel):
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


class StoredChatMessageResponse(BaseModel):
    id: int | str
    session_id: str
    sender_type: ChatMessageSender
    content: str
    metadata: ChatMessageMetadataSchema
    created_at: datetime


class PaginatedChatMessagesResponse(BaseModel):
    session_id: str
    messages: list[StoredChatMessageResponse] = Field(default_factory=list)
    page: int
    limit: int
    total_count: int
    has_more: bool
