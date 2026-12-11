from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    thread_id: str
    emotion: str
    user_emotion: str
    assistant_mood: str
    emotion_intensity: float
    affection_delta: int
    affection_points: int
    relationship_tier: str
    animation: str
    animation_cooldown_remaining: int
    response_style: str
    recalled_context: str
    judge_probabilities: dict[str, float]
