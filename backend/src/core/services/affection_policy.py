from src.domain.models.assistant import (
    AffectionPolicyConfig,
    AttitudeTarget,
    EmotionEvaluation,
    RelationshipTier,
    UserAttitude,
)


class AffectionPolicy:
    """Evaluates affection delta and streaks from user attitude, target, and confidence."""

    def __init__(self, config: AffectionPolicyConfig | None = None):
        self._config = config or AffectionPolicyConfig()

    @property
    def config(self) -> AffectionPolicyConfig:
        return self._config

    @staticmethod
    def _has_attitude_signal(evaluation: EmotionEvaluation) -> bool:
        return (
            evaluation.user_attitude != UserAttitude.NEUTRAL
            or evaluation.attitude_target != AttitudeTarget.UNCLEAR
            or evaluation.attitude_confidence > 0.0
            or bool(evaluation.attitude_probabilities)
        )

    def apply(
        self,
        evaluation: EmotionEvaluation,
        current_affection: int,
        positive_streak: int = 0,
        negative_streak: int = 0,
    ) -> tuple[int, int, RelationshipTier, int, int]:
        """Compute gated affection delta, updated points, relationship tier, and next streaks."""
        if self._has_attitude_signal(evaluation):
            attitude = evaluation.to_attitude_assessment()
            base_delta = self._config.calculate_affection_delta(attitude)
            final_delta, next_pos_streak, next_neg_streak = self._config.apply_streak(
                base_delta=base_delta,
                positive_streak=positive_streak,
                negative_streak=negative_streak,
                attitude=attitude,
            )
        else:
            final_delta, next_pos_streak, next_neg_streak = self._config.apply_streak(
                base_delta=evaluation.affection_delta,
                positive_streak=positive_streak,
                negative_streak=negative_streak,
                attitude=None,
            )

        updated_points = self._config.clamp_points(current_affection + final_delta)
        updated_tier = self._config.tier_for(updated_points)
        return final_delta, updated_points, updated_tier, next_pos_streak, next_neg_streak
