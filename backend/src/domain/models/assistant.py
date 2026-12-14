from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field

from src.domain.models.chat import ChatMessage

MIN_AFFECTION_POINTS = 0
MAX_AFFECTION_POINTS = 100


class EmotionType(str, Enum):
    """Emotional state felt by the user or expressed by the assistant."""

    HAPPY = "happy"
    EXCITED = "excited"
    CURIOUS = "curious"
    NEUTRAL = "neutral"
    SAD = "sad"
    ANNOYED = "annoyed"
    ANGRY = "angry"


class UserAttitude(str, Enum):
    """Interpersonal attitude of the user toward the assistant."""

    WARM = "warm"
    FRIENDLY = "friendly"
    NEUTRAL = "neutral"
    CRITICAL = "critical"
    RUDE = "rude"
    HOSTILE = "hostile"


class AttitudeTarget(str, Enum):
    """Target to whom the user's emotion or attitude is directed."""

    ASSISTANT = "assistant"
    EXTERNAL_PROBLEM = "external_problem"
    THIRD_PARTY = "third_party"
    SELF = "self"
    UNCLEAR = "unclear"


class AttitudeAssessment(BaseModel):
    """Structured output for user attitude, target, communicative intent, and confidence."""

    label: UserAttitude = UserAttitude.NEUTRAL
    target: AttitudeTarget = AttitudeTarget.UNCLEAR
    intent: str = "chat"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)


class AffectionPolicyConfig(BaseModel):
    """Configurable bounds, tier cutoffs, two-layer gate, and streak rules for affection."""

    min_points: int = 0
    max_points: int = 100
    initial_points: int = 50
    tier_cold_max: int = 25
    tier_neutral_max: int = 50
    tier_warm_max: int = 75
    attitude_confidence_threshold: float = 0.80
    friendly_delta: int = 1
    warm_delta: int = 2
    rude_delta: int = -1
    hostile_delta: int = -2
    positive_streak_step: int = 1
    positive_streak_bonus: float = 0.5
    positive_streak_max_delta: int = 3
    negative_streak_step: int = 1
    negative_streak_bonus: float = 0.5
    negative_streak_max_delta: int = 3
    negative_streak_decay: int = 1
    neutral_resets_streak: bool = False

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

    def calculate_affection_delta(self, attitude: AttitudeAssessment) -> int:
        """Apply the two-layer gate (target + confidence + label) for base affection delta."""
        if attitude.target != AttitudeTarget.ASSISTANT:
            return 0
        if attitude.confidence < float(self.attitude_confidence_threshold):
            return 0
        if attitude.label in {UserAttitude.NEUTRAL, UserAttitude.CRITICAL}:
            return 0
        delta_map = {
            UserAttitude.FRIENDLY: abs(int(self.friendly_delta)),
            UserAttitude.WARM: abs(int(self.warm_delta)),
            UserAttitude.RUDE: -abs(int(self.rude_delta)),
            UserAttitude.HOSTILE: -abs(int(self.hostile_delta)),
        }
        return delta_map.get(attitude.label, 0)

    def _compute_streaked_delta(self, base_delta: int, next_streak: int) -> int:
        if base_delta > 0:
            step = max(1, int(self.positive_streak_step))
            bonus = int(((next_streak - 1) // step) * max(0.0, float(self.positive_streak_bonus)))
            max_cap = max(abs(int(base_delta)), int(self.positive_streak_max_delta))
            return min(max_cap, base_delta + bonus)
        step = max(1, int(self.negative_streak_step))
        penalty = int(((next_streak - 1) // step) * max(0.0, float(self.negative_streak_bonus)))
        max_cap = max(abs(int(base_delta)), int(self.negative_streak_max_delta))
        return max(-max_cap, base_delta - penalty)

    def apply_streak(
        self,
        base_delta: int,
        positive_streak: int = 0,
        negative_streak: int = 0,
        attitude: AttitudeAssessment | None = None,
    ) -> tuple[int, int, int]:
        """Apply confidence/target-gated streak progression with dedicated negative decay."""
        cur_pos = max(0, int(positive_streak))
        cur_neg = max(0, int(negative_streak))
        threshold = float(self.attitude_confidence_threshold)

        if attitude is not None:
            if attitude.label == UserAttitude.CRITICAL:
                return 0, cur_pos, cur_neg
            if attitude.confidence < threshold:
                return 0, cur_pos, cur_neg
            if attitude.target != AttitudeTarget.ASSISTANT:
                base_delta = 0

        if base_delta > 0:
            next_pos = cur_pos + 1
            return self._compute_streaked_delta(base_delta, next_pos), next_pos, 0
        if base_delta < 0:
            next_neg = cur_neg + 1
            return self._compute_streaked_delta(base_delta, next_neg), 0, next_neg
        if self.neutral_resets_streak:
            return 0, 0, 0
        decayed_neg = max(0, cur_neg - max(0, int(self.negative_streak_decay)))
        return 0, cur_pos, decayed_neg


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
    GUARDED = "guarded"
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
    positive_streak: int = Field(default=0, ge=0)
    negative_streak: int = Field(default=0, ge=0)
    animation_cooldown_remaining: int = Field(default=0, ge=0)
    available_animations: list[str] = Field(default_factory=list)


class EmotionEvaluation(BaseModel):
    emotion: EmotionType
    emotion_intensity: float = Field(..., ge=0.0, le=1.0)
    user_attitude: UserAttitude = UserAttitude.NEUTRAL
    attitude_target: AttitudeTarget = AttitudeTarget.UNCLEAR
    intent: str = "chat"
    attitude_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    affection_delta: int = 0
    animation: str = ""
    facial_expression: str = ""
    response_style: ResponseStyle = ResponseStyle.NEUTRAL_POLITE
    assistant_mood: EmotionType = EmotionType.NEUTRAL
    positive_streak: int = Field(default=0, ge=0)
    negative_streak: int = Field(default=0, ge=0)
    is_informational: bool = False
    probabilities: dict[str, float] = Field(default_factory=dict)
    attitude_probabilities: dict[str, float] = Field(default_factory=dict)

    @property
    def user_emotion(self) -> EmotionType:
        return self.emotion

    def to_attitude_assessment(self) -> AttitudeAssessment:
        return AttitudeAssessment(
            label=self.user_attitude,
            target=self.attitude_target,
            intent=self.intent,
            confidence=self.attitude_confidence,
            probabilities=self.attitude_probabilities,
        )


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
