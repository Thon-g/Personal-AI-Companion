from typing import Sequence

from src.core.services.affection_policy import AffectionPolicy
from src.core.services.mood_policy import MoodTransitionPolicy, ResponseStylePolicy
from src.core.services.presentation_policy import AnimationSelector, PresentationPolicy
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    AttitudeAssessment,
    EmotionEvaluation,
    EmotionType,
    RelationshipTier,
    ResponseStyle,
)

__all__ = [
    "AffectionPolicy",
    "AnimationSelector",
    "EmotionPolicy",
    "MoodTransitionPolicy",
    "PresentationPolicy",
    "ResponseStylePolicy",
]


class EmotionPolicy:
    """Facade composing AffectionPolicy, MoodTransitionPolicy, ResponseStylePolicy, and PresentationPolicy."""

    def __init__(
        self,
        animation_selector: PresentationPolicy | None = None,
        affection_config: AffectionPolicyConfig | None = None,
        mood_policy: MoodTransitionPolicy | None = None,
        style_policy: ResponseStylePolicy | None = None,
        affection_policy: AffectionPolicy | None = None,
    ):
        self._selector = animation_selector or PresentationPolicy()
        self._affection_config = affection_config or AffectionPolicyConfig()
        self._affection_policy = affection_policy or AffectionPolicy(self._affection_config)
        self._mood_policy = mood_policy or MoodTransitionPolicy(
            attitude_confidence_threshold=self._affection_config.attitude_confidence_threshold
        )
        self._style_policy = style_policy or ResponseStylePolicy()

    @property
    def animation_selector(self) -> PresentationPolicy:
        return self._selector

    @property
    def presentation_policy(self) -> PresentationPolicy:
        return self._selector

    @property
    def affection_policy(self) -> AffectionPolicy:
        return self._affection_policy

    @property
    def mood_policy(self) -> MoodTransitionPolicy:
        return self._mood_policy

    @property
    def affection_config(self) -> AffectionPolicyConfig:
        return self._affection_config

    def pre_filter_animations(
        self,
        available_animations: Sequence[str],
        tier: RelationshipTier | None = None,
        previous_mood: EmotionType = EmotionType.NEUTRAL,
        cooldown_remaining: int = 0,
    ) -> list[str]:
        """Pre-filter animation choices using cooldown and previous mood without tier lock."""
        del tier
        if not available_animations:
            return []
        if cooldown_remaining > 0:
            idle = self._selector.find_idle_animation(available_animations)
            return [idle] if idle else []
        if previous_mood in {EmotionType.ANGRY, EmotionType.ANNOYED}:
            return self._selector.filter_candidates(
                available_animations=available_animations,
                mood=EmotionType.ANNOYED,
            )
        return list(available_animations)

    def resolve_mood(
        self,
        previous_mood: EmotionType,
        user_emotion: EmotionType,
        affection_delta: int,
        emotion_intensity: float,
        new_tier: RelationshipTier | None = None,
        positive_streak: int = 0,
        attitude: AttitudeAssessment | None = None,
    ) -> EmotionType:
        """Delegate mood resolution without clamping mood by affection tier."""
        del new_tier
        return self._mood_policy.resolve_mood(
            previous_mood=previous_mood,
            user_emotion=user_emotion,
            emotion_intensity=emotion_intensity,
            attitude=attitude,
            affection_delta=affection_delta,
            positive_streak=positive_streak,
        )

    def resolve_response_style(
        self,
        requested_style: ResponseStyle,
        tier: RelationshipTier,
        mood: EmotionType,
        user_emotion: EmotionType,
    ) -> ResponseStyle:
        """Delegate response style selection honoring mood and relationship closeness."""
        return self._style_policy.resolve_response_style(
            requested_style=requested_style,
            tier=tier,
            mood=mood,
            user_emotion=user_emotion,
        )

    def apply(
        self,
        evaluation: EmotionEvaluation,
        previous_mood: EmotionType,
        current_affection: int,
        cooldown_remaining: int,
        available_animations: Sequence[str],
        positive_streak: int = 0,
        negative_streak: int = 0,
    ) -> tuple[EmotionEvaluation, int, RelationshipTier, int]:
        """Execute independent affection, mood, response style, and presentation policies."""
        (
            final_delta,
            updated_points,
            updated_tier,
            next_pos_streak,
            next_neg_streak,
        ) = self._affection_policy.apply(
            evaluation=evaluation,
            current_affection=current_affection,
            positive_streak=positive_streak,
            negative_streak=negative_streak,
        )

        attitude = (
            evaluation.to_attitude_assessment()
            if AffectionPolicy._has_attitude_signal(evaluation)
            else None
        )
        assistant_mood = self._mood_policy.resolve_mood(
            previous_mood=previous_mood,
            user_emotion=evaluation.emotion,
            emotion_intensity=evaluation.emotion_intensity,
            attitude=attitude,
            affection_delta=final_delta,
            positive_streak=next_pos_streak,
        )
        response_style = self._style_policy.resolve_response_style(
            requested_style=evaluation.response_style,
            tier=updated_tier,
            mood=assistant_mood,
            user_emotion=evaluation.emotion,
        )
        facial_expression = self._selector.select_facial_expression(
            mood=assistant_mood,
            user_emotion=evaluation.emotion,
            intensity=evaluation.emotion_intensity,
            is_informational=evaluation.is_informational,
            intent=evaluation.intent,
        )
        selected_animation, next_cooldown = self._selector.select_animation(
            candidate=evaluation.animation,
            available_animations=available_animations,
            mood=assistant_mood,
            intensity=evaluation.emotion_intensity,
            is_informational=evaluation.is_informational,
            cooldown_remaining=cooldown_remaining,
        )

        gated_evaluation = EmotionEvaluation(
            emotion=evaluation.emotion,
            emotion_intensity=evaluation.emotion_intensity,
            user_attitude=evaluation.user_attitude,
            attitude_target=evaluation.attitude_target,
            intent=evaluation.intent,
            attitude_confidence=evaluation.attitude_confidence,
            affection_delta=final_delta,
            animation=selected_animation,
            facial_expression=facial_expression,
            response_style=response_style,
            assistant_mood=assistant_mood,
            positive_streak=next_pos_streak,
            negative_streak=next_neg_streak,
            is_informational=evaluation.is_informational,
            probabilities=evaluation.probabilities,
            attitude_probabilities=evaluation.attitude_probabilities,
        )
        return gated_evaluation, updated_points, updated_tier, next_cooldown
