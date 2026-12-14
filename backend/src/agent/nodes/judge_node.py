from typing import Any
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from src.agent.nodes.helpers import extract_message_text, find_latest_human_message
from src.agent.state import AgentState
from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.interfaces.judge import BaseJudgeService
from src.core.services.emotion_policy import EmotionPolicy
from src.domain.models.assistant import (
    EmotionType,
    JudgeContext,
)
from src.domain.models.chat import ChatMessage, ChatRole


def _to_domain_role(message: BaseMessage) -> ChatRole:
    if isinstance(message, AIMessage):
        return ChatRole.ASSISTANT
    if isinstance(message, SystemMessage):
        return ChatRole.SYSTEM
    return ChatRole.USER


def _parse_mood(raw_mood: Any) -> EmotionType:
    try:
        return EmotionType(str(raw_mood))
    except ValueError:
        return EmotionType.NEUTRAL


class JudgeNode:
    """LangGraph node running BaseJudgeService and applying EmotionPolicy."""

    def __init__(
        self,
        judge_service: BaseJudgeService,
        animation_catalog: BaseAnimationCatalog | None = None,
        emotion_policy: EmotionPolicy | None = None,
    ):
        self._judge_service = judge_service
        self._animation_catalog = animation_catalog
        self._emotion_policy = emotion_policy or EmotionPolicy()

    def _build_context(self, state: AgentState) -> tuple[JudgeContext, list[str]]:
        messages = state.get("messages", [])
        affection_cfg = self._emotion_policy.affection_config
        current_points = affection_cfg.clamp_points(
            state.get("affection_points", affection_cfg.initial_points)
        )
        current_tier = affection_cfg.tier_for(current_points)
        previous_mood = _parse_mood(state.get("assistant_mood", EmotionType.NEUTRAL.value))
        positive_streak = max(0, int(state.get("positive_streak", 0)))
        negative_streak = max(0, int(state.get("negative_streak", 0)))
        cooldown_remaining = max(0, int(state.get("animation_cooldown_remaining", 0)))

        target_index, user_message = find_latest_human_message(messages)
        if not user_message:
            user_message = "Hello"

        history_slice = messages[:target_index] if target_index > 0 else []
        recent_history: list[ChatMessage] = []
        for msg in history_slice[-4:]:
            text = extract_message_text(msg.content).strip()
            if text:
                recent_history.append(
                    ChatMessage(role=_to_domain_role(msg), content=text)
                )

        all_animations = (
            self._animation_catalog.list_animations()
            if self._animation_catalog is not None
            else []
        )
        filtered_animations = self._emotion_policy.pre_filter_animations(
            available_animations=all_animations,
            tier=current_tier,
            previous_mood=previous_mood,
            cooldown_remaining=cooldown_remaining,
        )

        context = JudgeContext(
            user_message=user_message,
            recent_history=recent_history,
            affection_points=current_points,
            relationship_tier=current_tier,
            previous_mood=previous_mood,
            positive_streak=positive_streak,
            negative_streak=negative_streak,
            animation_cooldown_remaining=cooldown_remaining,
            available_animations=filtered_animations,
        )
        return context, all_animations

    async def __call__(self, state: AgentState) -> dict[str, Any]:
        context, all_animations = self._build_context(state)
        raw_evaluation = await self._judge_service.evaluate(context)
        gated_eval, updated_points, updated_tier, next_cooldown = (
            self._emotion_policy.apply(
                evaluation=raw_evaluation,
                previous_mood=context.previous_mood,
                current_affection=context.affection_points,
                cooldown_remaining=context.animation_cooldown_remaining,
                available_animations=all_animations,
                positive_streak=context.positive_streak,
                negative_streak=context.negative_streak,
            )
        )

        return {
            "emotion": gated_eval.emotion.value,
            "user_emotion": gated_eval.user_emotion.value,
            "user_attitude": gated_eval.user_attitude.value,
            "attitude_target": gated_eval.attitude_target.value,
            "attitude_intent": gated_eval.intent,
            "attitude_confidence": gated_eval.attitude_confidence,
            "assistant_mood": gated_eval.assistant_mood.value,
            "emotion_intensity": gated_eval.emotion_intensity,
            "affection_delta": gated_eval.affection_delta,
            "affection_points": updated_points,
            "positive_streak": gated_eval.positive_streak,
            "negative_streak": gated_eval.negative_streak,
            "relationship_tier": updated_tier.value,
            "animation": gated_eval.animation,
            "facial_expression": gated_eval.facial_expression,
            "animation_cooldown_remaining": next_cooldown,
            "response_style": gated_eval.response_style.value,
            "judge_probabilities": gated_eval.probabilities,
        }
