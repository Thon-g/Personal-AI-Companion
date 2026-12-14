from src.domain.models.assistant import (
    AttitudeAssessment,
    AttitudeTarget,
    EmotionType,
    RelationshipTier,
    ResponseStyle,
    UserAttitude,
)


class MoodTransitionPolicy:
    """Transitions assistant mood using user emotion and inertia without tier locking."""

    def __init__(self, attitude_confidence_threshold: float = 0.80):
        self._attitude_confidence_threshold = float(attitude_confidence_threshold)

    def _is_directed_negative(
        self,
        attitude: AttitudeAssessment | None,
        affection_delta: int,
        user_emotion: EmotionType,
    ) -> tuple[bool, bool]:
        if attitude is not None and (
            attitude.label != UserAttitude.NEUTRAL
            or attitude.target != AttitudeTarget.UNCLEAR
            or attitude.confidence > 0.0
        ):
            directed = (
                attitude.target == AttitudeTarget.ASSISTANT
                and attitude.confidence >= self._attitude_confidence_threshold
            )
            return (
                directed and attitude.label == UserAttitude.HOSTILE,
                directed and attitude.label == UserAttitude.RUDE,
            )

        # Synthetic/legacy fallback when AttitudeAssessment is not supplied.
        non_hostile_emotion = user_emotion in {
            EmotionType.HAPPY,
            EmotionType.EXCITED,
            EmotionType.SAD,
        }
        return (
            affection_delta <= -2 and user_emotion == EmotionType.ANGRY,
            affection_delta < 0 and not non_hostile_emotion,
        )

    def resolve_mood(
        self,
        previous_mood: EmotionType,
        user_emotion: EmotionType,
        emotion_intensity: float,
        attitude: AttitudeAssessment | None = None,
        affection_delta: int = 0,
        positive_streak: int = 0,
    ) -> EmotionType:
        """Compute next assistant mood from previous mood, user emotion, and attitude target."""
        is_hostile, is_rude = self._is_directed_negative(
            attitude=attitude,
            affection_delta=affection_delta,
            user_emotion=user_emotion,
        )

        if is_hostile or (is_rude and previous_mood == EmotionType.ANNOYED and affection_delta <= -2):
            if previous_mood in {EmotionType.HAPPY, EmotionType.EXCITED}:
                return EmotionType.ANNOYED
            return EmotionType.ANGRY

        if is_rude:
            if previous_mood in {EmotionType.HAPPY, EmotionType.EXCITED}:
                return EmotionType.NEUTRAL
            if previous_mood == EmotionType.ANGRY:
                return EmotionType.ANGRY
            return EmotionType.ANNOYED

        if attitude is not None and attitude.label == UserAttitude.CRITICAL:
            if previous_mood == EmotionType.ANGRY:
                return EmotionType.ANNOYED
            if user_emotion == EmotionType.CURIOUS:
                return EmotionType.CURIOUS
            return EmotionType.NEUTRAL

        is_external_vent = (
            user_emotion == EmotionType.SAD
            or (
                user_emotion in {EmotionType.ANNOYED, EmotionType.ANGRY}
                and attitude is not None
                and attitude.target
                in {
                    AttitudeTarget.EXTERNAL_PROBLEM,
                    AttitudeTarget.THIRD_PARTY,
                    AttitudeTarget.SELF,
                }
            )
        )
        if is_external_vent:
            if previous_mood == EmotionType.ANGRY:
                return EmotionType.ANNOYED
            if previous_mood == EmotionType.ANNOYED:
                return EmotionType.NEUTRAL
            return EmotionType.SAD

        is_positive_turn = user_emotion in {EmotionType.HAPPY, EmotionType.EXCITED} or (
            attitude is not None
            and attitude.target == AttitudeTarget.ASSISTANT
            and attitude.confidence >= self._attitude_confidence_threshold
            and attitude.label in {UserAttitude.FRIENDLY, UserAttitude.WARM}
        )
        if is_positive_turn:
            is_warm_praise = (
                attitude is not None
                and attitude.target == AttitudeTarget.ASSISTANT
                and attitude.label == UserAttitude.WARM
                and attitude.confidence >= self._attitude_confidence_threshold
            )
            if previous_mood == EmotionType.ANGRY:
                if (affection_delta >= 2 or is_warm_praise) and emotion_intensity >= 0.85:
                    return EmotionType.NEUTRAL
                return EmotionType.ANNOYED
            if previous_mood == EmotionType.ANNOYED:
                if positive_streak >= 2 and (affection_delta >= 2 or is_warm_praise):
                    return EmotionType.HAPPY
                return EmotionType.NEUTRAL
            if previous_mood == EmotionType.SAD:
                if emotion_intensity >= 0.70 or positive_streak >= 2 or affection_delta >= 2:
                    return EmotionType.HAPPY
                return EmotionType.NEUTRAL
            if (
                user_emotion == EmotionType.EXCITED
                and emotion_intensity >= 0.75
                and (previous_mood in {EmotionType.HAPPY, EmotionType.EXCITED} or positive_streak >= 2 or affection_delta >= 2)
            ):
                return EmotionType.EXCITED
            if emotion_intensity >= 0.55 or affection_delta >= 1 or positive_streak >= 2:
                return EmotionType.HAPPY
            return EmotionType.HAPPY if previous_mood == EmotionType.HAPPY else EmotionType.NEUTRAL

        if previous_mood == EmotionType.ANGRY:
            return EmotionType.ANNOYED
        if previous_mood == EmotionType.ANNOYED:
            return EmotionType.NEUTRAL
        if previous_mood == EmotionType.SAD:
            return EmotionType.NEUTRAL
        if previous_mood == EmotionType.EXCITED:
            return EmotionType.HAPPY
        if previous_mood == EmotionType.HAPPY:
            return EmotionType.NEUTRAL
        if user_emotion == EmotionType.CURIOUS:
            return EmotionType.CURIOUS
        return EmotionType.NEUTRAL


class ResponseStylePolicy:
    """Applies relationship intimacy and mood coherence to choose LLM response style."""

    def resolve_response_style(
        self,
        requested_style: ResponseStyle,
        tier: RelationshipTier,
        mood: EmotionType,
        user_emotion: EmotionType,
    ) -> ResponseStyle:
        """Select response tone honoring mood first and relationship tier intimacy second."""
        if mood == EmotionType.ANGRY:
            return ResponseStyle.SHORT_COLD
        if mood == EmotionType.ANNOYED:
            return (
                ResponseStyle.SHORT_COLD
                if tier in {RelationshipTier.COLD, RelationshipTier.NEUTRAL}
                else ResponseStyle.GUARDED
            )
        if mood == EmotionType.SAD and user_emotion in {EmotionType.SAD, EmotionType.ANNOYED}:
            return ResponseStyle.CARING

        if tier == RelationshipTier.COLD:
            if requested_style == ResponseStyle.SHORT_COLD:
                return ResponseStyle.SHORT_COLD
            if mood in {EmotionType.HAPPY, EmotionType.EXCITED} and requested_style in {
                ResponseStyle.FRIENDLY,
                ResponseStyle.ENTHUSIASTIC,
            }:
                return ResponseStyle.FRIENDLY
            return ResponseStyle.NEUTRAL_POLITE

        if requested_style in {ResponseStyle.SHORT_COLD, ResponseStyle.GUARDED}:
            requested_style = ResponseStyle.NEUTRAL_POLITE
        if mood in {EmotionType.HAPPY, EmotionType.EXCITED} and tier in {
            RelationshipTier.WARM,
            RelationshipTier.CLOSE,
        }:
            return (
                ResponseStyle.ENTHUSIASTIC
                if mood == EmotionType.EXCITED
                else ResponseStyle.FRIENDLY
            )
        if requested_style == ResponseStyle.ENTHUSIASTIC and (
            tier == RelationshipTier.NEUTRAL or mood != EmotionType.EXCITED
        ):
            return ResponseStyle.FRIENDLY
        return requested_style
