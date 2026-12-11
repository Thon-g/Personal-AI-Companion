from pathlib import PurePosixPath
from typing import Sequence

from src.domain.models.assistant import (
    AffectionPolicyConfig,
    EmotionEvaluation,
    EmotionType,
    RelationshipTier,
    ResponseStyle,
)


def _animation_category(animation_path: str) -> str:
    parsed = PurePosixPath(animation_path.replace("\\", "/"))
    if len(parsed.parts) > 1:
        return parsed.parts[0].upper()
    return "OTHER"


def _is_idle_path(animation_path: str) -> bool:
    stem = PurePosixPath(animation_path.replace("\\", "/")).stem.lower()
    return "idle" in stem


class AnimationSelector:
    """Filters animation candidates by tier/mood and enforces Idle priority + cooldown."""

    def __init__(
        self,
        intensity_threshold: float = 0.68,
        cooldown_turns: int = 2,
    ):
        self._intensity_threshold = max(0.0, min(1.0, float(intensity_threshold)))
        self._cooldown_turns = max(0, int(cooldown_turns))

    @staticmethod
    def find_idle_animation(animations: Sequence[str]) -> str:
        if not animations:
            return ""
        for anim in animations:
            stem = PurePosixPath(anim.replace("\\", "/")).stem.lower()
            if _animation_category(anim) == "NEU" and stem == "idle":
                return anim
        for anim in animations:
            if _animation_category(anim) == "NEU" and _is_idle_path(anim):
                return anim
        for anim in animations:
            if PurePosixPath(anim.replace("\\", "/")).stem.lower() == "idle":
                return anim
        for anim in animations:
            if _is_idle_path(anim):
                return anim
        for anim in animations:
            if _animation_category(anim) == "NEU":
                return anim
        return animations[0]

    def _allowed_categories(
        self, tier: RelationshipTier, mood: EmotionType
    ) -> set[str]:
        if tier == RelationshipTier.COLD:
            return {"NEU", "NEG"}
        if mood in {EmotionType.ANGRY, EmotionType.ANNOYED, EmotionType.SAD}:
            return {"NEU", "NEG"}
        if mood in {EmotionType.HAPPY, EmotionType.EXCITED}:
            return {"NEU", "POS", "OTHER"}
        return {"NEU", "OTHER"}

    def filter_candidates(
        self,
        available_animations: Sequence[str],
        tier: RelationshipTier,
        mood: EmotionType,
    ) -> list[str]:
        if not available_animations:
            return []
        allowed = self._allowed_categories(tier, mood)
        filtered = [
            anim for anim in available_animations if _animation_category(anim) in allowed
        ]
        if filtered:
            return filtered
        idle = self.find_idle_animation(available_animations)
        return [idle] if idle else list(available_animations)

    def select_animation(
        self,
        candidate: str,
        available_animations: Sequence[str],
        tier: RelationshipTier,
        mood: EmotionType,
        intensity: float,
        is_informational: bool,
        cooldown_remaining: int,
    ) -> tuple[str, int]:
        if not available_animations:
            return candidate, max(0, cooldown_remaining - 1)

        idle_anim = self.find_idle_animation(available_animations)
        eligible = self.filter_candidates(available_animations, tier, mood)
        eligible_expressive = [
            anim for anim in eligible if anim != idle_anim and not _is_idle_path(anim)
        ]

        should_stay_idle = (
            is_informational
            or mood in {EmotionType.NEUTRAL, EmotionType.CURIOUS}
            or intensity < self._intensity_threshold
            or cooldown_remaining > 0
            or not eligible_expressive
        )
        if should_stay_idle:
            return idle_anim, max(0, cooldown_remaining - 1)

        if candidate in eligible_expressive:
            return candidate, self._cooldown_turns

        preferred_category = (
            "POS"
            if mood in {EmotionType.HAPPY, EmotionType.EXCITED}
            else "NEG"
        )
        for anim in eligible_expressive:
            if _animation_category(anim) == preferred_category:
                return anim, self._cooldown_turns

        return idle_anim, max(0, cooldown_remaining - 1)


class EmotionPolicy:
    """Applies emotional inertia, relationship tier gates, and animation selection."""

    def __init__(
        self,
        animation_selector: AnimationSelector | None = None,
        affection_config: AffectionPolicyConfig | None = None,
    ):
        self._selector = animation_selector or AnimationSelector()
        self._affection_config = affection_config or AffectionPolicyConfig()

    @property
    def animation_selector(self) -> AnimationSelector:
        return self._selector

    @property
    def affection_config(self) -> AffectionPolicyConfig:
        return self._affection_config

    def pre_filter_animations(
        self,
        available_animations: Sequence[str],
        tier: RelationshipTier,
        previous_mood: EmotionType,
        cooldown_remaining: int,
    ) -> list[str]:
        if not available_animations:
            return []
        if cooldown_remaining > 0:
            idle = self._selector.find_idle_animation(available_animations)
            return [idle] if idle else []
        if tier == RelationshipTier.COLD or previous_mood in {
            EmotionType.ANGRY,
            EmotionType.ANNOYED,
        }:
            return self._selector.filter_candidates(
                available_animations,
                RelationshipTier.COLD if tier == RelationshipTier.COLD else tier,
                EmotionType.ANNOYED if previous_mood in {EmotionType.ANGRY, EmotionType.ANNOYED} else previous_mood,
            )
        return list(available_animations)

    def _clamp_mood_to_tier(
        self, mood: EmotionType, tier: RelationshipTier
    ) -> EmotionType:
        if tier == RelationshipTier.COLD and mood in {
            EmotionType.HAPPY,
            EmotionType.EXCITED,
        }:
            return EmotionType.NEUTRAL
        if tier == RelationshipTier.NEUTRAL and mood == EmotionType.EXCITED:
            return EmotionType.HAPPY
        return mood

    def resolve_mood(
        self,
        previous_mood: EmotionType,
        user_emotion: EmotionType,
        affection_delta: int,
        emotion_intensity: float,
        new_tier: RelationshipTier,
    ) -> EmotionType:
        if affection_delta <= -4 or (
            user_emotion == EmotionType.ANGRY and emotion_intensity >= 0.75
        ):
            if previous_mood in {EmotionType.HAPPY, EmotionType.EXCITED}:
                resolved = EmotionType.ANNOYED
            else:
                resolved = EmotionType.ANGRY
        elif user_emotion in {EmotionType.ANNOYED, EmotionType.ANGRY} or affection_delta <= -2:
            if previous_mood in {EmotionType.HAPPY, EmotionType.EXCITED}:
                resolved = EmotionType.NEUTRAL
            elif previous_mood == EmotionType.ANGRY:
                resolved = EmotionType.ANGRY
            elif previous_mood == EmotionType.ANNOYED and affection_delta <= -3:
                resolved = EmotionType.ANGRY
            else:
                resolved = EmotionType.ANNOYED
        elif user_emotion == EmotionType.SAD and affection_delta >= -1:
            if previous_mood == EmotionType.ANGRY:
                resolved = EmotionType.ANNOYED
            elif previous_mood == EmotionType.ANNOYED:
                resolved = EmotionType.NEUTRAL
            elif new_tier != RelationshipTier.COLD:
                resolved = EmotionType.SAD
            else:
                resolved = EmotionType.NEUTRAL
        elif user_emotion in {EmotionType.HAPPY, EmotionType.EXCITED} and affection_delta >= 1:
            if previous_mood == EmotionType.ANGRY:
                resolved = (
                    EmotionType.NEUTRAL
                    if (affection_delta >= 4 and emotion_intensity >= 0.85)
                    else EmotionType.ANNOYED
                )
            elif previous_mood == EmotionType.ANNOYED:
                resolved = EmotionType.NEUTRAL
            elif previous_mood == EmotionType.SAD:
                resolved = (
                    EmotionType.HAPPY
                    if (affection_delta >= 4 and new_tier in {RelationshipTier.WARM, RelationshipTier.CLOSE})
                    else EmotionType.NEUTRAL
                )
            elif (
                user_emotion == EmotionType.EXCITED
                and emotion_intensity >= 0.75
                and affection_delta >= 3
                and (previous_mood == EmotionType.HAPPY or affection_delta >= 4)
            ):
                resolved = EmotionType.EXCITED
            elif emotion_intensity >= 0.55:
                resolved = EmotionType.HAPPY
            else:
                resolved = previous_mood if previous_mood == EmotionType.HAPPY else EmotionType.NEUTRAL
        else:
            if previous_mood == EmotionType.ANGRY:
                resolved = EmotionType.ANNOYED if affection_delta >= 0 else EmotionType.ANGRY
            elif previous_mood == EmotionType.ANNOYED:
                resolved = EmotionType.NEUTRAL if affection_delta >= 0 else EmotionType.ANNOYED
            elif previous_mood == EmotionType.SAD:
                resolved = EmotionType.NEUTRAL
            elif previous_mood == EmotionType.EXCITED:
                resolved = EmotionType.HAPPY
            elif previous_mood == EmotionType.HAPPY:
                resolved = EmotionType.NEUTRAL
            elif user_emotion == EmotionType.CURIOUS:
                resolved = EmotionType.CURIOUS
            else:
                resolved = EmotionType.NEUTRAL

        return self._clamp_mood_to_tier(resolved, new_tier)

    def resolve_response_style(
        self,
        requested_style: ResponseStyle,
        tier: RelationshipTier,
        mood: EmotionType,
        user_emotion: EmotionType,
    ) -> ResponseStyle:
        if mood == EmotionType.ANGRY:
            return ResponseStyle.SHORT_COLD
        if mood == EmotionType.ANNOYED:
            return (
                ResponseStyle.SHORT_COLD
                if tier == RelationshipTier.COLD
                else ResponseStyle.NEUTRAL_POLITE
            )
        if tier == RelationshipTier.COLD:
            return (
                ResponseStyle.SHORT_COLD
                if requested_style == ResponseStyle.SHORT_COLD
                else ResponseStyle.NEUTRAL_POLITE
            )
        if mood == EmotionType.SAD and user_emotion == EmotionType.SAD:
            return ResponseStyle.CARING
        if (
            requested_style == ResponseStyle.ENTHUSIASTIC
            and (tier == RelationshipTier.NEUTRAL or mood != EmotionType.EXCITED)
        ):
            return ResponseStyle.FRIENDLY
        return requested_style

    def apply(
        self,
        evaluation: EmotionEvaluation,
        previous_mood: EmotionType,
        current_affection: int,
        cooldown_remaining: int,
        available_animations: Sequence[str],
    ) -> tuple[EmotionEvaluation, int, RelationshipTier, int]:
        updated_points = self._affection_config.clamp_points(
            current_affection + evaluation.affection_delta
        )
        updated_tier = self._affection_config.tier_for(updated_points)

        assistant_mood = self.resolve_mood(
            previous_mood=previous_mood,
            user_emotion=evaluation.emotion,
            affection_delta=evaluation.affection_delta,
            emotion_intensity=evaluation.emotion_intensity,
            new_tier=updated_tier,
        )
        response_style = self.resolve_response_style(
            requested_style=evaluation.response_style,
            tier=updated_tier,
            mood=assistant_mood,
            user_emotion=evaluation.emotion,
        )
        selected_animation, next_cooldown = self._selector.select_animation(
            candidate=evaluation.animation,
            available_animations=available_animations,
            tier=updated_tier,
            mood=assistant_mood,
            intensity=evaluation.emotion_intensity,
            is_informational=evaluation.is_informational,
            cooldown_remaining=cooldown_remaining,
        )

        gated_evaluation = EmotionEvaluation(
            emotion=evaluation.emotion,
            emotion_intensity=evaluation.emotion_intensity,
            affection_delta=evaluation.affection_delta,
            animation=selected_animation,
            response_style=response_style,
            assistant_mood=assistant_mood,
            is_informational=evaluation.is_informational,
            probabilities=evaluation.probabilities,
        )
        return gated_evaluation, updated_points, updated_tier, next_cooldown
