from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field

from src.domain.models.chat import ChatMessage

MIN_AFFECTION_POINTS = 0
MAX_AFFECTION_POINTS = 100


class EmotionType(str, Enum):
    HAPPY = "happy"
    EXCITED = "excited"
    CURIOUS = "curious"
    NEUTRAL = "neutral"
    SAD = "sad"
    ANNOYED = "annoyed"
    ANGRY = "angry"


class AffectionPolicyConfig(BaseModel):
    """Configurable bounds, tier cutoffs, and asymmetric scoring rules for affection."""

    min_points: int = 0
    max_points: int = 100
    initial_points: int = 50
    tier_cold_max: int = 25
    tier_neutral_max: int = 50
    tier_warm_max: int = 75
    neutral_score: float = 2.0
    positive_scale: float = 1.5
    positive_max_delta: int = 3
    negative_scale: float = 3.0
    negative_max_delta: int = 8
    angry_penalty_extra: int = 2
    annoyed_penalty_extra: int = 1

    def clamp_points(self, points: int) -> int:
        low = min(self.min_points, self.max_points)
        high = max(self.min_points, self.max_points)
        return max(low, min(high, int(points)))

    def tier_for(self, points: int) -> "RelationshipTier":
        clamped = self.clamp_points(points)
        if clamped < self.tier_cold_max:
            return RelationshipTier.COLD
        if clamped < self.tier_neutral_max:
            return RelationshipTier.NEUTRAL
        if clamped < self.tier_warm_max:
            return RelationshipTier.WARM
        return RelationshipTier.CLOSE

    def compute_delta(
        self,
        raw_score: float,
        emotion: EmotionType | None = None,
    ) -> int:
        diff = float(raw_score) - float(self.neutral_score)
        max_pos = max(0, int(self.positive_max_delta))
        max_neg = max(0, int(self.negative_max_delta))

        if diff >= 0:
            if emotion in {EmotionType.ANGRY, EmotionType.ANNOYED} and diff < 0.25:
                delta = 0
            else:
                delta = min(max_pos, max(0, int(round(diff * self.positive_scale))))
        else:
            delta = int(round(diff * self.negative_scale))
            if emotion == EmotionType.ANGRY:
                delta -= max(0, int(self.angry_penalty_extra))
            elif emotion == EmotionType.ANNOYED:
                delta -= max(0, int(self.annoyed_penalty_extra))
            delta = max(-max_neg, min(0, delta))

        if emotion == EmotionType.ANGRY and delta >= 0 and raw_score <= self.neutral_score:
            penalty = max(1, int(self.angry_penalty_extra))
            delta = max(-max_neg, -penalty)
        elif (
            emotion == EmotionType.ANNOYED
            and delta > 0
            and raw_score <= self.neutral_score + 0.3
        ):
            delta = 0
        return delta


DEFAULT_AFFECTION_POLICY = AffectionPolicyConfig()


def clamp_affection_points(
    points: int,
    config: AffectionPolicyConfig | None = None,
) -> int:
    """Clamp affection score into the configured [min_points, max_points] range."""
    cfg = config or DEFAULT_AFFECTION_POLICY
    return cfg.clamp_points(points)


class RelationshipTier(str, Enum):
    COLD = "cold"
    NEUTRAL = "neutral"
    WARM = "warm"
    CLOSE = "close"

    @classmethod
    def from_affection(
        cls,
        points: int,
        config: AffectionPolicyConfig | None = None,
    ) -> "RelationshipTier":
        cfg = config or DEFAULT_AFFECTION_POLICY
        return cfg.tier_for(points)


class ResponseStyle(str, Enum):
    SHORT_COLD = "short_cold"
    NEUTRAL_POLITE = "neutral_polite"
    FRIENDLY = "friendly"
    ENTHUSIASTIC = "enthusiastic"
    CARING = "caring"


class JudgeContext(BaseModel):
    user_message: str = Field(..., min_length=1)
    recent_history: list[ChatMessage] = Field(default_factory=list)
    affection_points: int = Field(default=50)
    relationship_tier: RelationshipTier = RelationshipTier.NEUTRAL
    previous_mood: EmotionType = EmotionType.NEUTRAL
    animation_cooldown_remaining: int = Field(default=0, ge=0)
    available_animations: list[str] = Field(default_factory=list)


class EmotionEvaluation(BaseModel):
    emotion: EmotionType
    emotion_intensity: float = Field(..., ge=0.0, le=1.0)
    affection_delta: int
    animation: str = ""
    response_style: ResponseStyle
    assistant_mood: EmotionType = EmotionType.NEUTRAL
    is_informational: bool = False
    probabilities: dict[str, float] = Field(default_factory=dict)

    @property
    def user_emotion(self) -> EmotionType:
        return self.emotion


class AgentResponse(BaseModel):
    content: str
    model: str
    provider: str
    thread_id: str
    emotion_evaluation: EmotionEvaluation
    assistant_mood: EmotionType = EmotionType.NEUTRAL
    affection_points: int
    relationship_tier: RelationshipTier
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentStreamEvent(BaseModel):
    event: Literal[
        "emotion_update",
        "play_animation",
        "tool_call",
        "tool_result",
        "text_chunk",
        "done",
        "error",
    ]
    data: dict[str, Any] = Field(default_factory=dict)
