from typing import Any
from pydantic import BaseModel, Field
from src.domain.models.chat import ChatMessage


class AgentChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    thread_id: str = Field(default="default", min_length=1)
    affection_points: int | None = None
    provider: str | None = None


class EmotionEvaluationSchema(BaseModel):
    emotion: str
    user_emotion: str = ""
    user_attitude: str = "neutral"
    attitude_target: str = "unclear"
    intent: str = "chat"
    attitude_confidence: float = 0.0
    assistant_mood: str = "neutral"
    emotion_intensity: float
    affection_delta: int
    positive_streak: int = 0
    negative_streak: int = 0
    animation: str
    facial_expression: str = ""
    response_style: str
    probabilities: dict[str, float] = Field(default_factory=dict)


class AgentChatResponse(BaseModel):
    content: str
    model: str
    provider: str
    thread_id: str
    assistant_mood: str = "neutral"
    affection_points: int
    relationship_tier: str
    emotion_evaluation: EmotionEvaluationSchema
    metadata: dict[str, Any] = Field(default_factory=dict)


class MCPToolInfoSchema(BaseModel):
    name: str
    description: str
    server: str = "builtin"
    available: bool = True


class MCPServerStatusSchema(BaseModel):
    name: str
    transport: str
    connected: bool
    tool_count: int = 0
    error: str | None = None


class AgentToolsResponse(BaseModel):
    enabled: bool
    builtin_enabled: bool
    tools: list[MCPToolInfoSchema] = Field(default_factory=list)
    servers: list[MCPServerStatusSchema] = Field(default_factory=list)


class ProviderOptionSchema(BaseModel):
    id: str
    model: str
    configured: bool = True


class AgentConfigResponse(BaseModel):
    active_provider: str
    active_model: str
    providers: list[ProviderOptionSchema] = Field(default_factory=list)
    animations: list[str] = Field(default_factory=list)
    default_idle: str = ""
    affection_min: int = 0
    affection_max: int = 100
