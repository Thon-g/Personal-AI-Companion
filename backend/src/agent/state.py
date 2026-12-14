from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    thread_id: str
    emotion: str
    user_emotion: str
    user_attitude: str
    attitude_target: str
    attitude_intent: str
    attitude_confidence: float
    assistant_mood: str
    emotion_intensity: float
    affection_delta: int
    affection_points: int
    positive_streak: int
    negative_streak: int
    relationship_tier: str
    animation: str
    facial_expression: str
    animation_cooldown_remaining: int
    response_style: str
    recalled_context: str
    judge_probabilities: dict[str, float]
