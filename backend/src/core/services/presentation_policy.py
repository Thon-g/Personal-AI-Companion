from pathlib import PurePosixPath
from typing import Sequence

from src.domain.models.assistant import EmotionType, RelationshipTier


def _animation_category(animation_path: str) -> str:
    parsed = PurePosixPath(animation_path.replace("\\", "/"))
    if len(parsed.parts) > 1:
        return parsed.parts[0].upper()
    return "OTHER"


def _is_idle_path(animation_path: str) -> bool:
    stem = PurePosixPath(animation_path.replace("\\", "/")).stem.lower()
    return "idle" in stem


class PresentationPolicy:
    """Selects facial expression and body animation from assistant mood, decoupled from affection."""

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

    def _allowed_categories(self, mood: EmotionType) -> set[str]:
        if mood in {EmotionType.ANGRY, EmotionType.ANNOYED, EmotionType.SAD}:
            return {"NEU", "NEG"}
        if mood in {EmotionType.HAPPY, EmotionType.EXCITED}:
            return {"NEU", "POS", "OTHER"}
        return {"NEU", "OTHER"}

    def filter_candidates(
        self,
        available_animations: Sequence[str],
        tier: RelationshipTier | None = None,
        mood: EmotionType = EmotionType.NEUTRAL,
    ) -> list[str]:
        """Filter animation candidates by mood category only (independent of affection tier)."""
        del tier
        if not available_animations:
            return []
        allowed = self._allowed_categories(mood)
        filtered = [
            anim for anim in available_animations if _animation_category(anim) in allowed
        ]
        if filtered:
            return filtered
        idle = self.find_idle_animation(available_animations)
        return [idle] if idle else list(available_animations)

    def select_facial_expression(
        self,
        mood: EmotionType,
        user_emotion: EmotionType,
        intensity: float,
        is_informational: bool = False,
        intent: str = "chat",
    ) -> str:
        """Choose responsive facial expression hint from mood and conversational curiosity."""
        del intensity
        if mood == EmotionType.EXCITED:
            return "excited"
        if mood == EmotionType.HAPPY:
            return "happy"
        if mood == EmotionType.SAD:
            return (
                "caring"
                if user_emotion in {EmotionType.SAD, EmotionType.ANNOYED}
                else "sad"
            )
        if mood == EmotionType.ANNOYED:
            return "annoyed"
        if mood == EmotionType.ANGRY:
            return "angry"
        if (
            mood == EmotionType.CURIOUS
            or user_emotion == EmotionType.CURIOUS
            or is_informational
            or intent == "question"
        ):
            return "curious"
        return "neutral"

    def _pick_mood_clip(
        self,
        eligible_expressive: Sequence[str],
        mood: EmotionType,
    ) -> str | None:
        if mood in {EmotionType.HAPPY, EmotionType.EXCITED}:
            preferred_cat = "POS"
            preferred_stems = ("excited", "happy", "wave") if mood == EmotionType.EXCITED else ("happy", "wave")
        elif mood == EmotionType.SAD:
            preferred_cat = "NEG"
            preferred_stems = ("sad",)
        elif mood in {EmotionType.ANGRY, EmotionType.ANNOYED}:
            preferred_cat = "NEG"
            preferred_stems = ("angry", "annoyed")
        elif mood == EmotionType.CURIOUS:
            preferred_cat = "NEU"
            preferred_stems = ("thinking", "curious")
        else:
            return None

        for stem in preferred_stems:
            for anim in eligible_expressive:
                if stem in PurePosixPath(anim.replace("\\", "/")).stem.lower():
                    return anim
        for anim in eligible_expressive:
            if _animation_category(anim) == preferred_cat:
                if mood == EmotionType.SAD and "angry" in anim.lower():
                    continue
                return anim
        return None

    def select_animation(
        self,
        candidate: str,
        available_animations: Sequence[str],
        tier: RelationshipTier | None = None,
        mood: EmotionType = EmotionType.NEUTRAL,
        intensity: float = 0.5,
        is_informational: bool = False,
        cooldown_remaining: int = 0,
    ) -> tuple[str, int]:
        """Choose expressive body animation when mood intensity warrants it; Idle is default."""
        del tier, is_informational
        if not available_animations:
            return candidate, max(0, cooldown_remaining - 1)

        idle_anim = self.find_idle_animation(available_animations)
        eligible = self.filter_candidates(available_animations, mood=mood)
        eligible_expressive = [
            anim for anim in eligible if anim != idle_anim and not _is_idle_path(anim)
        ]

        should_stay_idle = (
            mood == EmotionType.NEUTRAL
            or intensity < self._intensity_threshold
            or cooldown_remaining > 0
            or not eligible_expressive
        )
        if should_stay_idle:
            return idle_anim, max(0, cooldown_remaining - 1)

        if candidate in eligible_expressive:
            if not (mood == EmotionType.SAD and "angry" in candidate.lower()):
                return candidate, self._cooldown_turns

        picked = self._pick_mood_clip(eligible_expressive, mood)
        if picked:
            return picked, self._cooldown_turns

        return idle_anim, max(0, cooldown_remaining - 1)


AnimationSelector = PresentationPolicy
