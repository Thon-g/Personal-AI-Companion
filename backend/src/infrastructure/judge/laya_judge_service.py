import asyncio
import logging
from pathlib import PurePosixPath
import re
import threading
from typing import Any, Sequence

from src.core.interfaces.judge import BaseJudgeService
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    EmotionEvaluation,
    EmotionType,
    JudgeContext,
    ResponseStyle,
)

logger = logging.getLogger(__name__)

_EMOTION_CRITERIA: dict[str, str] = {
    EmotionType.HAPPY.value: "Cheerful, grateful, friendly, playful, or warm message",
    EmotionType.EXCITED.value: "High enthusiasm, celebration, hype, or strong eagerness",
    EmotionType.CURIOUS.value: "Thoughtful question or genuine curiosity",
    EmotionType.NEUTRAL.value: "Calm, factual, casual, or emotionally neutral",
    EmotionType.SAD.value: "Sadness, disappointment, hurt, loneliness, or discouragement",
    EmotionType.ANNOYED.value: "Mild irritation, impatience, sarcasm, or dismissiveness",
    EmotionType.ANGRY.value: "Hostile, insulting, aggressive, or strongly angry tone",
}

_AFFECTION_LEVELS: list[str] = [
    "Hostile, insulting, or deeply disrespectful toward the assistant",
    "Mildly rude, cold, or dismissive toward the assistant",
    "Neutral or purely informational without warmth or hostility",
    "Polite, friendly, engaging, or appreciative toward the assistant",
    "Warm, affectionate, supportive, or delightfully engaging",
]

_STYLE_CRITERIA: dict[str, str] = {
    ResponseStyle.SHORT_COLD.value: "Brief, guarded, cool tone for rude user or cold relationship",
    ResponseStyle.NEUTRAL_POLITE.value: "Balanced, polite, calm reply for ordinary neutral chat",
    ResponseStyle.FRIENDLY.value: "Warm, upbeat, conversational reply for pleasant chat",
    ResponseStyle.ENTHUSIASTIC.value: "High-energy, expressive, cheerful reply matching hype or warmth",
    ResponseStyle.CARING.value: "Gentle, empathetic, comforting reply when user feels down",
}

_IMPORTANCE_LEVELS: list[str] = [
    "Trivial small talk with no lasting user facts or preferences",
    "Minor conversational remark with weak long-term relevance",
    "Moderately useful context about user mood or current topic",
    "Meaningful personal preference, event, or ongoing goal",
    "Critical identity fact, strong preference, or memorable promise",
]

_CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "POS": "Positive upbeat expression or body motion",
    "NEG": "Negative, sad, or upset expression or body motion",
    "NEU": "Neutral, calm, or attentive stance or motion",
}


def _describe_animation(animation_path: str) -> str:
    parsed = PurePosixPath(animation_path.replace("\\", "/"))
    parts = parsed.parts
    stem = parsed.stem
    readable_name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", stem)
    readable_name = readable_name.replace("_", " ").replace("-", " ").strip().lower()
    if len(parts) > 1:
        category_key = parts[0].upper()
        prefix = _CATEGORY_DESCRIPTIONS.get(
            category_key, f"Avatar animation in {parts[0]}"
        )
        return f"{prefix}: {readable_name}" if readable_name else prefix
    return f"Avatar animation: {readable_name}" if readable_name else animation_path


class LayaJudgeService(BaseJudgeService):
    """Non-autoregressive Judge service backed by Laya System 1 inference."""

    def __init__(
        self,
        model_id_or_path: str,
        subfolder: str | None = "multilingual",
        device: str | None = "auto",
        agent: Any | None = None,
        affection_config: AffectionPolicyConfig | None = None,
    ):
        self._model_id_or_path = model_id_or_path
        self._subfolder = subfolder.strip() or None if isinstance(subfolder, str) else subfolder
        self._device = (
            None
            if not device or device.strip().lower() == "auto"
            else device.strip()
        )
        self._agent = agent
        self._affection_config = affection_config or AffectionPolicyConfig()
        self._load_lock = threading.Lock()

    def _get_agent(self) -> Any:
        if self._agent is None:
            with self._load_lock:
                if self._agent is None:
                    import laya

                    logger.info(
                        "Loading Laya judge model=%s subfolder=%s device=%s",
                        self._model_id_or_path,
                        self._subfolder,
                        self._device or "auto",
                    )
                    self._agent = laya.load(
                        model_id_or_path=self._model_id_or_path,
                        subfolder=self._subfolder,
                        device=self._device,
                    )
        return self._agent

    def _build_animation_criteria(self, animations: Sequence[str]) -> dict[str, str]:
        return {anim: _describe_animation(anim) for anim in animations}

    def _pick_fallback_animation(self, animations: Sequence[str]) -> str:
        if not animations:
            return ""
        for anim in animations:
            normalized = anim.replace("\\", "/").lower()
            if normalized.startswith("neu/") or "idle" in normalized:
                return anim
        return animations[0]

    def _build_payload(
        self, context: JudgeContext
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str]]:
        animations = list(context.available_animations)
        state = {
            "relationship_tier": context.relationship_tier.value,
            "affection_points": context.affection_points,
            "previous_mood": context.previous_mood.value,
            "recent_history": [
                {"role": msg.role.value, "content": msg.content}
                for msg in context.recent_history[-4:]
            ],
            "user_message": context.user_message,
        }
        questions: dict[str, dict[str, Any]] = {
            "emotion": {
                "type": "choice",
                "instructions": "Classify the user's primary emotional tone in user_message.",
                "criteria": _EMOTION_CRITERIA,
            },
            "affection_impact": {
                "type": "score",
                "instructions": "Score how friendly or respectful the user_message is toward the assistant.",
                "criteria": _AFFECTION_LEVELS,
            },
            "response_style": {
                "type": "choice",
                "instructions": "Select the best assistant reply style given relationship_tier, previous_mood, and user_message.",
                "criteria": _STYLE_CRITERIA,
            },
            "is_informational": {
                "type": "noul",
                "instructions": "Is the user_message mainly a factual/informational question, task request, or neutral small talk rather than a strong emotional expression?",
                "criteria": {
                    "true": "Asking for facts, documents, coding help, or neutral routine conversation",
                    "false": "Expressing clear personal emotion, praise, affection, frustration, or anger",
                },
            },
        }
        if len(animations) > 1:
            questions["animation"] = {
                "type": "choice",
                "instructions": "Pick the avatar animation that best fits the user_message and tone.",
                "criteria": self._build_animation_criteria(animations),
            }
        return state, questions, animations

    def _predict_sync(
        self, state: dict[str, Any], questions: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        agent = self._get_agent()
        return agent.predict(state, questions)

    def _warmup_sync(self) -> None:
        agent = self._get_agent()
        if hasattr(agent, "warmup"):
            agent.warmup()

    def _parse_enum(self, enum_cls: Any, value: Any, default: Any) -> Any:
        try:
            return enum_cls(str(value))
        except ValueError:
            return default

    def _parse_evaluation(
        self, raw_result: dict[str, Any], animations: Sequence[str]
    ) -> EmotionEvaluation:
        answers = raw_result.get("answers", {})

        emotion_ans = answers.get("emotion", {})
        emotion = self._parse_enum(
            EmotionType, emotion_ans.get("choice"), EmotionType.NEUTRAL
        )
        emotion_probs_raw = emotion_ans.get("probabilities", {})
        emotion_probs = {
            str(k): round(float(v), 4) for k, v in emotion_probs_raw.items()
        }
        intensity = emotion_probs.get(
            emotion.value, float(emotion_ans.get("answer_confidence", 0.5))
        )
        intensity = max(0.0, min(1.0, float(intensity)))

        affection_ans = answers.get("affection_impact", {})
        exp_score = float(affection_ans.get("score", self._affection_config.neutral_score))
        affection_delta = self._affection_config.compute_delta(
            exp_score,
            emotion=emotion,
        )

        style_ans = answers.get("response_style", {})
        response_style = self._parse_enum(
            ResponseStyle, style_ans.get("choice"), ResponseStyle.NEUTRAL_POLITE
        )

        info_ans = answers.get("is_informational", {})
        is_informational = float(info_ans.get("noul", 0.0)) >= 0.6

        if len(animations) == 1:
            animation = animations[0]
        elif animations:
            anim_ans = answers.get("animation", {})
            chosen_anim = anim_ans.get("choice")
            animation = (
                chosen_anim
                if chosen_anim in animations
                else self._pick_fallback_animation(animations)
            )
        else:
            animation = ""

        return EmotionEvaluation(
            emotion=emotion,
            emotion_intensity=round(intensity, 4),
            affection_delta=affection_delta,
            animation=animation,
            response_style=response_style,
            is_informational=is_informational,
            probabilities=emotion_probs,
        )

    def _fallback_evaluation(self, animations: Sequence[str]) -> EmotionEvaluation:
        return EmotionEvaluation(
            emotion=EmotionType.NEUTRAL,
            emotion_intensity=0.5,
            affection_delta=0,
            animation=self._pick_fallback_animation(animations),
            response_style=ResponseStyle.NEUTRAL_POLITE,
            probabilities={},
        )

    async def evaluate(self, context: JudgeContext) -> EmotionEvaluation:
        state, questions, animations = self._build_payload(context)
        try:
            raw_result = await asyncio.to_thread(self._predict_sync, state, questions)
            return self._parse_evaluation(raw_result, animations)
        except Exception:
            logger.exception("Laya judge evaluation failed; falling back to neutral evaluation")
            return self._fallback_evaluation(animations)

    async def warmup(self) -> None:
        await asyncio.to_thread(self._warmup_sync)

    async def score_importance(self, text: str) -> float:
        if not text.strip():
            return 0.0
        questions = {
            "importance": {
                "type": "score",
                "instructions": "Rate how important this memory summary is to remember long-term.",
                "criteria": _IMPORTANCE_LEVELS,
            }
        }
        try:
            raw = await asyncio.to_thread(
                self._predict_sync, {"memory_summary": text}, questions
            )
            score_ans = raw.get("answers", {}).get("importance", {})
            exp_score = float(score_ans.get("score", 2.0))
            return max(0.0, min(1.0, round(exp_score / 4.0, 4)))
        except Exception:
            logger.exception("Laya importance scoring failed; falling back to 0.5")
            return 0.5

    async def shortlist_tools(
        self,
        query: str,
        tool_descriptions: dict[str, str],
        recent_history: list[dict[str, str]] | None = None,
        max_tools: int = 3,
        noul_threshold: float = 0.35,
    ) -> list[str]:
        if not tool_descriptions or max_tools <= 0:
            return []
        clean_query = query.strip()
        if not clean_query:
            return []

        criteria = {
            name: (desc.strip()[:160] or f"Execute {name}")
            for name, desc in tool_descriptions.items()
        }
        questions: dict[str, dict[str, Any]] = {
            "needs_tool": {
                "type": "noul",
                "instructions": (
                    "Does this request require calling a tool (current time, math calculation, "
                    "document/CV lookup, webpage reading, or web search) rather than casual chat?"
                ),
                "criteria": {
                    "true": "Needs factual lookup, personal documents, calculation, time, or web info",
                    "false": "Pure greeting, emotional expression, or casual banter without tools",
                },
            }
        }
        if len(criteria) > 1:
            questions["relevant_tool"] = {
                "type": "choice",
                "instructions": "Select the tool most relevant to answering the user request.",
                "criteria": criteria,
            }

        state: dict[str, Any] = {
            "user_message": clean_query,
            "recent_history": (recent_history or [])[-4:],
        }
        try:
            raw = await asyncio.to_thread(self._predict_sync, state, questions)
        except Exception:
            logger.exception("Laya tool shortlist failed; falling back to default tools")
            return list(criteria.keys())[:max_tools]

        answers = raw.get("answers", {})
        needs_ans = answers.get("needs_tool", {})
        needs_score = float(needs_ans.get("noul", 1.0))
        if needs_score < noul_threshold:
            return []

        if len(criteria) == 1:
            return list(criteria.keys())

        choice_ans = answers.get("relevant_tool", {})
        probs = choice_ans.get("probabilities", {})
        if isinstance(probs, dict) and probs:
            ranked = sorted(
                ((name, float(probs.get(name, 0.0))) for name in criteria),
                key=lambda item: item[1],
                reverse=True,
            )
            return [name for name, _ in ranked[:max_tools]]

        chosen = choice_ans.get("choice")
        if chosen in criteria:
            remaining = [name for name in criteria if name != chosen]
            return [str(chosen), *remaining[: max_tools - 1]]
        return list(criteria.keys())[:max_tools]
