import asyncio
import logging
from pathlib import PurePosixPath
import re
import threading
from typing import Any, Sequence

from src.core.interfaces.judge import BaseJudgeService
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    AttitudeAssessment,
    AttitudeTarget,
    EmotionEvaluation,
    EmotionType,
    JudgeContext,
    ResponseStyle,
    UserAttitude,
)

logger = logging.getLogger(__name__)

_EMOTION_CRITERIA: dict[str, str] = {
    EmotionType.HAPPY.value: "User feels cheerful, grateful, amused, pleased, or warm",
    EmotionType.EXCITED.value: "User feels enthusiastic, amazed, hyped, or strongly eager",
    EmotionType.CURIOUS.value: "User feels inquisitive, interested, or eager to ask and learn",
    EmotionType.NEUTRAL.value: "User sounds calm, matter-of-fact, casual, or emotionally neutral",
    EmotionType.SAD.value: "User feels sad, tired, hurt, lonely, or discouraged",
    EmotionType.ANNOYED.value: "User feels frustrated, stressed, impatient, or irritated by a situation or person",
    EmotionType.ANGRY.value: "User feels strongly angry, furious, or outraged",
}

_ATTITUDE_CRITERIA: dict[str, str] = {
    UserAttitude.WARM.value: "Warm praise, heartfelt compliments, admiration, affection, or encouragement aimed at the assistant",
    UserAttitude.FRIENDLY.value: "Polite, kind, appreciative, pleasant, or engaging behavior toward the assistant",
    UserAttitude.NEUTRAL.value: "Ordinary question, coding help, casual chat, or venting not treating the assistant negatively",
    UserAttitude.CRITICAL.value: "Constructive critique, disagreement, pointing out an error, or asking the assistant to improve without insults",
    UserAttitude.RUDE.value: "Dismissive, cold, impatient, sarcastic, or disrespectful behavior directed at the assistant",
    UserAttitude.HOSTILE.value: "Direct insults, profanity, abuse, aggression, or hostility attacking the assistant",
}

_TARGET_CRITERIA: dict[str, str] = {
    AttitudeTarget.ASSISTANT.value: "Directed directly at the AI assistant Sora (praising, thanking, critiquing, or attacking Sora)",
    AttitudeTarget.EXTERNAL_PROBLEM.value: "Directed at bugs, code errors, lag, tools, deadlines, or an external technical/life problem",
    AttitudeTarget.THIRD_PARTY.value: "Directed at another person, company, colleague, teacher, or outside party",
    AttitudeTarget.SELF.value: "Directed at the user themselves (personal fatigue, pride, or self-reflection)",
    AttitudeTarget.UNCLEAR.value: "Ambiguous target, routine informational query, or no specific party targeted",
}

_INTENT_CRITERIA: dict[str, str] = {
    "question": "Asking for information, explanation, document lookup, or coding help",
    "venting": "Expressing frustration, fatigue, or sadness about work, bugs, or external circumstances",
    "feedback": "Giving constructive critique or requesting clarification/correction from the assistant",
    "praise": "Complimenting, thanking, or encouraging the assistant",
    "insult": "Attacking, mocking, dismissing rudely, or insulting the assistant",
    "chat": "Casual greeting, banter, joke, story, or personal sharing",
}

_PRAISE_CUE_RE = re.compile(
    r"\b(khen\s+bạn|khen\s+nha|xịn\s+quá|xịn\s+thật|xịn\s+phết|hay\s+ghê|giỏi\s+ghê|giỏi\s+quá|xuất\s+sắc|tuyệt\s+vời|đỉnh\s+quá|dễ\s+thương)\b",
    re.IGNORECASE,
)
_CRITICAL_FEEDBACK_RE = re.compile(
    r"\b(khó\s*hiểu|chưa\s*đúng|sai\s*rồi|dài\s*quá|ngắn\s*hơn|viết\s*lại|giải\s*thích\s*lại|chưa\s*ổn)\b",
    re.IGNORECASE,
)
_EXTERNAL_VENT_RE = re.compile(
    r"\b(lag\s+vậy|lag\s+quá|code\s+mãi|không\s+chạy|lỗi\s+hoài|lỗi\s+này|mệt\s+quá|mệt\s+thật|chán\s+ghê|áp\s+lực|bug)\b",
    re.IGNORECASE,
)
_ASSISTANT_BLAME_RE = re.compile(
    r"\b(mày|ngu|im\s+đi|nói\s+nhảm|chán\s+ốm|bực\s+mình\s+với\s+bạn|bạn\s+dở|bạn\s+tệ|vô\s+dụng|cút)\b",
    re.IGNORECASE,
)


def _enrich_user_message_for_judge(user_message: str) -> str:
    clean = (user_message or "").strip()
    if not clean:
        return clean
    if _ASSISTANT_BLAME_RE.search(clean):
        return f"{clean} (direct hostility, rude dismissal, or insult targeted at the assistant)"
    if _PRAISE_CUE_RE.search(clean):
        return f"{clean} (warm genuine praise and compliment targeted at the assistant)"
    if _CRITICAL_FEEDBACK_RE.search(clean):
        return f"{clean} (constructive feedback asking the assistant to improve, not an insult)"
    if _EXTERNAL_VENT_RE.search(clean):
        return f"{clean} (user venting about external work or technical problem, not directed at the assistant)"
    return clean


_STYLE_CRITERIA: dict[str, str] = {
    ResponseStyle.SHORT_COLD.value: "Brief, guarded, cool tone for hostile or rude user toward assistant",
    ResponseStyle.NEUTRAL_POLITE.value: "Balanced, polite, calm reply for ordinary neutral chat",
    ResponseStyle.FRIENDLY.value: "Warm, upbeat, conversational reply for pleasant chat",
    ResponseStyle.ENTHUSIASTIC.value: "High-energy, expressive, cheerful reply matching hype or excitement",
    ResponseStyle.CARING.value: "Gentle, empathetic, comforting reply when user feels down or stressed",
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


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, num))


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
            "user_message": _enrich_user_message_for_judge(context.user_message),
        }
        questions: dict[str, dict[str, Any]] = {
            "user_emotion": {
                "type": "choice",
                "instructions": "Classify what emotion the user is feeling in user_message, regardless of who caused it.",
                "criteria": _EMOTION_CRITERIA,
            },
            "user_attitude": {
                "type": "choice",
                "instructions": "Classify the user's interpersonal attitude specifically toward the assistant (Sora) in user_message.",
                "criteria": _ATTITUDE_CRITERIA,
            },
            "target": {
                "type": "choice",
                "instructions": "Identify who or what the user's emotion or attitude in user_message is directed at.",
                "criteria": _TARGET_CRITERIA,
            },
            "intent": {
                "type": "choice",
                "instructions": "Classify the user's primary communicative intent in user_message.",
                "criteria": _INTENT_CRITERIA,
            },
            "response_style": {
                "type": "choice",
                "instructions": "Select the best assistant reply style given relationship_tier, previous_mood, and user_message.",
                "criteria": _STYLE_CRITERIA,
            },
            "is_informational": {
                "type": "noul",
                "instructions": "Is the user_message mainly a factual/informational question, coding help, or external technical remark rather than direct praise or insult?",
                "criteria": {
                    "true": "Asking for facts, documents, coding help, or neutral routine conversation",
                    "false": "Expressing strong personal emotion, praise, affection, frustration, or anger toward Sora",
                },
            },
        }
        if len(animations) > 1:
            questions["animation"] = {
                "type": "choice",
                "instructions": "Pick the avatar animation that best fits the user_message and emotional tone.",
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
            return enum_cls(str(value).strip().lower())
        except ValueError:
            return default

    def _compute_attitude_confidence(
        self,
        attitude_ans: dict[str, Any],
        label: UserAttitude,
        attitude_probs: dict[str, float],
    ) -> float:
        if attitude_probs:
            top_prob = _clamp01(attitude_probs.get(label.value, 0.0))
            if label in {UserAttitude.WARM, UserAttitude.FRIENDLY}:
                pos_prob = _clamp01(
                    attitude_probs.get(UserAttitude.WARM.value, 0.0)
                    + attitude_probs.get(UserAttitude.FRIENDLY.value, 0.0)
                )
                return round(max(top_prob, pos_prob), 4)
            if label in {UserAttitude.RUDE, UserAttitude.HOSTILE}:
                neg_prob = _clamp01(
                    attitude_probs.get(UserAttitude.RUDE.value, 0.0)
                    + attitude_probs.get(UserAttitude.HOSTILE.value, 0.0)
                )
                return round(max(top_prob, neg_prob), 4)
            explicit_conf = _clamp01(attitude_ans.get("answer_confidence", top_prob))
            return round(max(top_prob, explicit_conf), 4)
        if "answer_confidence" in attitude_ans:
            return round(_clamp01(attitude_ans.get("answer_confidence")), 4)
        if "confidence" in attitude_ans:
            return round(_clamp01(attitude_ans.get("confidence")), 4)
        if "choice" in attitude_ans:
            return 1.0
        return 0.0

    def _parse_evaluation(
        self, raw_result: dict[str, Any], animations: Sequence[str]
    ) -> EmotionEvaluation:
        answers = raw_result.get("answers", {})

        emotion_ans = answers.get("user_emotion") or answers.get("emotion", {})
        emotion = self._parse_enum(
            EmotionType, emotion_ans.get("choice"), EmotionType.NEUTRAL
        )
        emotion_probs_raw = emotion_ans.get("probabilities", {})
        emotion_probs = (
            {str(k): round(float(v), 4) for k, v in emotion_probs_raw.items()}
            if isinstance(emotion_probs_raw, dict)
            else {}
        )
        raw_intensity = emotion_probs.get(
            emotion.value, emotion_ans.get("answer_confidence", 0.5)
        )
        intensity = _clamp01(raw_intensity, default=0.5)

        attitude_ans = answers.get("user_attitude") or answers.get("affection_impact", {})
        user_attitude = self._parse_enum(
            UserAttitude, attitude_ans.get("choice"), UserAttitude.NEUTRAL
        )
        att_probs_raw = attitude_ans.get("probabilities", {})
        att_probs = (
            {str(k): round(float(v), 4) for k, v in att_probs_raw.items()}
            if isinstance(att_probs_raw, dict)
            else {}
        )
        attitude_confidence = self._compute_attitude_confidence(
            attitude_ans, user_attitude, att_probs
        )

        target_ans = answers.get("target", {})
        attitude_target = self._parse_enum(
            AttitudeTarget, target_ans.get("choice"), AttitudeTarget.UNCLEAR
        )

        info_ans = answers.get("is_informational", {})
        is_informational = _clamp01(info_ans.get("noul", 0.0)) >= 0.6

        intent_ans = answers.get("intent", {})
        raw_intent = str(intent_ans.get("choice") or "").strip().lower()
        intent = raw_intent or ("question" if is_informational else "chat")

        style_ans = answers.get("response_style", {})
        response_style = self._parse_enum(
            ResponseStyle, style_ans.get("choice"), ResponseStyle.NEUTRAL_POLITE
        )

        attitude = AttitudeAssessment(
            label=user_attitude,
            target=attitude_target,
            intent=intent,
            confidence=attitude_confidence,
            probabilities=att_probs,
        )
        affection_delta = self._affection_config.calculate_affection_delta(attitude)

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
            user_attitude=user_attitude,
            attitude_target=attitude_target,
            intent=intent,
            attitude_confidence=attitude_confidence,
            affection_delta=affection_delta,
            animation=animation,
            response_style=response_style,
            is_informational=is_informational,
            probabilities=emotion_probs,
            attitude_probabilities=att_probs,
        )

    def _fallback_evaluation(self, animations: Sequence[str]) -> EmotionEvaluation:
        return EmotionEvaluation(
            emotion=EmotionType.NEUTRAL,
            emotion_intensity=0.5,
            user_attitude=UserAttitude.NEUTRAL,
            attitude_target=AttitudeTarget.UNCLEAR,
            intent="chat",
            attitude_confidence=0.0,
            affection_delta=0,
            animation=self._pick_fallback_animation(animations),
            response_style=ResponseStyle.NEUTRAL_POLITE,
            probabilities={},
            attitude_probabilities={},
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
