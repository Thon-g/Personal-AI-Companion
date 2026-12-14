import sys
import unittest
from pathlib import Path
from typing import Any, AsyncIterator

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from src.agent.graph import LangGraphAgentService
from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.llm import BaseLLMService
from src.core.services.emotion_policy import (
    AnimationSelector,
    EmotionPolicy,
    MoodTransitionPolicy,
    PresentationPolicy,
)
from src.di.container import Container
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    AttitudeAssessment,
    AttitudeTarget,
    EmotionEvaluation,
    EmotionType,
    JudgeContext,
    RelationshipTier,
    ResponseStyle,
    UserAttitude,
)
from src.domain.models.chat import ChatMessage, ChatRole, LLMResponse

ALL_TEST_ANIMATIONS = [
    "POS/Happy.fbx",
    "POS/Dance.fbx",
    "POS/Thankful.fbx",
    "NEU/Idle.fbx",
    "NEU/Thinking.fbx",
    "NEG/Sad.fbx",
    "NEG/Angry.fbx",
]


class FakeCatalog(BaseAnimationCatalog):
    def __init__(self, animations: list[str] | None = None):
        self._animations = list(animations if animations is not None else ALL_TEST_ANIMATIONS)

    def list_animations(self) -> list[str]:
        return list(self._animations)


class FakeChatModel(BaseChatModel):
    model: str = "fake-mood-llm"
    recorded_batches: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "fake-mood-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.recorded_batches.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Ok"))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.recorded_batches.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Ok"))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
        self.recorded_batches.append(list(messages))
        chunk = ChatGenerationChunk(message=AIMessageChunk(content="Ok"))
        yield chunk


class FakeLLMService(BaseLLMService):
    def __init__(self, chat_model: BaseChatModel):
        self._chat_model = chat_model

    async def generate(self, messages):
        return LLMResponse(content="unused", model="fake", provider="fake")

    async def stream(self, messages):
        yield "unused"

    def get_chat_model(self) -> BaseChatModel:
        return self._chat_model


class SequenceJudgeService(BaseJudgeService):
    def __init__(self, sequence: list[EmotionEvaluation]):
        self._sequence = list(sequence)
        self.contexts: list[JudgeContext] = []

    async def evaluate(self, context: JudgeContext) -> EmotionEvaluation:
        self.contexts.append(context)
        return self._sequence.pop(0)


class TestDecoupledPoliciesAndInertia(unittest.TestCase):
    def test_emotional_inertia_prevents_angry_to_happy_jump(self):
        mood_policy = MoodTransitionPolicy()

        next_mood = mood_policy.resolve_mood(
            previous_mood=EmotionType.ANGRY,
            user_emotion=EmotionType.HAPPY,
            emotion_intensity=0.85,
            attitude=AttitudeAssessment(
                label=UserAttitude.FRIENDLY,
                target=AttitudeTarget.ASSISTANT,
                confidence=0.88,
            ),
            affection_delta=1,
        )
        self.assertEqual(next_mood, EmotionType.ANNOYED)

        after_strong_warm = mood_policy.resolve_mood(
            previous_mood=EmotionType.ANGRY,
            user_emotion=EmotionType.HAPPY,
            emotion_intensity=0.90,
            attitude=AttitudeAssessment(
                label=UserAttitude.WARM,
                target=AttitudeTarget.ASSISTANT,
                confidence=0.92,
            ),
            affection_delta=2,
        )
        self.assertEqual(after_strong_warm, EmotionType.NEUTRAL)

    def test_mood_and_presentation_decoupled_from_affection_tier(self):
        policy = EmotionPolicy(PresentationPolicy(intensity_threshold=0.65, cooldown_turns=2))

        # Low affection (cold tier = 10) must still allow happy mood and smiling animation when appropriate
        cold_pre = policy.pre_filter_animations(
            available_animations=ALL_TEST_ANIMATIONS,
            tier=RelationshipTier.COLD,
            previous_mood=EmotionType.NEUTRAL,
            cooldown_remaining=0,
        )
        self.assertIn("POS/Happy.fbx", cold_pre)

        happy_at_low_affection = EmotionEvaluation(
            emotion=EmotionType.HAPPY,
            emotion_intensity=0.90,
            user_attitude=UserAttitude.FRIENDLY,
            attitude_target=AttitudeTarget.ASSISTANT,
            intent="chat",
            attitude_confidence=0.90,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.ENTHUSIASTIC,
        )
        gated_low, points, tier, _ = policy.apply(
            evaluation=happy_at_low_affection,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=10,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
        )
        self.assertEqual(points, 11)
        self.assertEqual(tier, RelationshipTier.COLD)
        self.assertEqual(gated_low.assistant_mood, EmotionType.HAPPY)
        self.assertEqual(gated_low.facial_expression, "happy")
        self.assertEqual(gated_low.animation, "POS/Happy.fbx")
        # Tier modulates intimacy of wording without locking emotional warmth
        self.assertEqual(gated_low.response_style, ResponseStyle.FRIENDLY)

        # High affection (close tier = 80) + neutral mood -> stays Idle
        neutral_at_high_affection = EmotionEvaluation(
            emotion=EmotionType.NEUTRAL,
            emotion_intensity=0.60,
            user_attitude=UserAttitude.NEUTRAL,
            attitude_target=AttitudeTarget.UNCLEAR,
            attitude_confidence=0.85,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.NEUTRAL_POLITE,
        )
        gated_high_neu, _, tier_high, _ = policy.apply(
            evaluation=neutral_at_high_affection,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=80,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
        )
        self.assertEqual(tier_high, RelationshipTier.CLOSE)
        self.assertEqual(gated_high_neu.assistant_mood, EmotionType.NEUTRAL)
        self.assertEqual(gated_high_neu.animation, "NEU/Idle.fbx")

        # High affection (close tier = 80) + sad mood -> selects caring/sad expression & NEG/Sad animation (not Angry)
        sad_at_high_affection = EmotionEvaluation(
            emotion=EmotionType.SAD,
            emotion_intensity=0.85,
            user_attitude=UserAttitude.NEUTRAL,
            attitude_target=AttitudeTarget.SELF,
            intent="venting",
            attitude_confidence=0.90,
            animation="NEG/Angry.fbx",
            response_style=ResponseStyle.CARING,
        )
        gated_high_sad, _, _, _ = policy.apply(
            evaluation=sad_at_high_affection,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=80,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
        )
        self.assertEqual(gated_high_sad.assistant_mood, EmotionType.SAD)
        self.assertEqual(gated_high_sad.facial_expression, "caring")
        self.assertEqual(gated_high_sad.animation, "NEG/Sad.fbx")

    def test_presentation_policy_facial_curious_on_informational_question(self):
        policy = EmotionPolicy(PresentationPolicy(intensity_threshold=0.68, cooldown_turns=2))

        info_neutral_eval = EmotionEvaluation(
            emotion=EmotionType.NEUTRAL,
            emotion_intensity=0.65,
            user_attitude=UserAttitude.NEUTRAL,
            attitude_target=AttitudeTarget.UNCLEAR,
            intent="question",
            attitude_confidence=0.85,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.NEUTRAL_POLITE,
            is_informational=True,
        )
        gated_info, _, _, cooldown_info = policy.apply(
            evaluation=info_neutral_eval,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=60,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
        )
        self.assertEqual(gated_info.facial_expression, "curious")
        self.assertEqual(gated_info.animation, "NEU/Idle.fbx")
        self.assertEqual(cooldown_info, 0)

        info_curious_eval = EmotionEvaluation(
            emotion=EmotionType.CURIOUS,
            emotion_intensity=0.82,
            user_attitude=UserAttitude.NEUTRAL,
            attitude_target=AttitudeTarget.UNCLEAR,
            intent="question",
            attitude_confidence=0.90,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.NEUTRAL_POLITE,
            is_informational=True,
        )
        gated_curious, _, _, cooldown_curious = policy.apply(
            evaluation=info_curious_eval,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=60,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
        )
        self.assertEqual(gated_curious.assistant_mood, EmotionType.CURIOUS)
        self.assertEqual(gated_curious.facial_expression, "curious")
        self.assertEqual(gated_curious.animation, "NEU/Thinking.fbx")
        self.assertEqual(cooldown_curious, 2)

    def test_vietnamese_scenarios_venting_critique_neutral_praise_insult(self):
        policy = EmotionPolicy(
            affection_config=AffectionPolicyConfig(
                attitude_confidence_threshold=0.80,
                positive_streak_step=1,
                positive_streak_bonus=0.5,
                positive_streak_max_delta=3,
                negative_streak_step=1,
                negative_streak_bonus=0.5,
                negative_streak_max_delta=3,
                negative_streak_decay=1,
                neutral_resets_streak=False,
            )
        )

        # Scenario 1: Venting about external coding issue ("Code mãi không chạy, lỗi này khó chịu thật")
        vent_eval = EmotionEvaluation(
            emotion=EmotionType.ANNOYED,
            emotion_intensity=0.85,
            user_attitude=UserAttitude.NEUTRAL,
            attitude_target=AttitudeTarget.EXTERNAL_PROBLEM,
            intent="venting",
            attitude_confidence=0.85,
            response_style=ResponseStyle.CARING,
        )
        res_vent, pts, _, _ = policy.apply(
            vent_eval,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=50,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
            positive_streak=2,
            negative_streak=0,
        )
        self.assertEqual(res_vent.affection_delta, 0)
        self.assertEqual(pts, 50)
        self.assertEqual((res_vent.positive_streak, res_vent.negative_streak), (2, 0))
        self.assertEqual(res_vent.assistant_mood, EmotionType.SAD)
        self.assertEqual(res_vent.response_style, ResponseStyle.CARING)
        self.assertEqual(res_vent.facial_expression, "caring")

        # Scenario 2: Constructive critique toward Sora ("Bạn giải thích đoạn này hơi khó hiểu")
        critique_eval = EmotionEvaluation(
            emotion=EmotionType.CURIOUS,
            emotion_intensity=0.70,
            user_attitude=UserAttitude.CRITICAL,
            attitude_target=AttitudeTarget.ASSISTANT,
            intent="feedback",
            attitude_confidence=0.92,
            response_style=ResponseStyle.NEUTRAL_POLITE,
        )
        res_crit, pts, _, _ = policy.apply(
            critique_eval,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=pts,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
            positive_streak=2,
            negative_streak=1,
        )
        self.assertEqual(res_crit.affection_delta, 0)
        self.assertEqual(pts, 50)
        # Critical neither penalizes nor alters streaks
        self.assertEqual((res_crit.positive_streak, res_crit.negative_streak), (2, 1))
        self.assertEqual(res_crit.assistant_mood, EmotionType.CURIOUS)

        # Scenario 3: Direct high-confidence insult ("Mày ngu quá") -> -2 base, streak increments
        insult_eval = EmotionEvaluation(
            emotion=EmotionType.ANGRY,
            emotion_intensity=0.92,
            user_attitude=UserAttitude.HOSTILE,
            attitude_target=AttitudeTarget.ASSISTANT,
            intent="insult",
            attitude_confidence=0.93,
            animation="NEG/Angry.fbx",
            response_style=ResponseStyle.SHORT_COLD,
        )
        res_ins1, pts, _, _ = policy.apply(
            insult_eval,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=50,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
            positive_streak=2,
            negative_streak=0,
        )
        self.assertEqual(res_ins1.affection_delta, -2)
        self.assertEqual(pts, 48)
        self.assertEqual((res_ins1.positive_streak, res_ins1.negative_streak), (0, 1))

        # Scenario 4: Repeated high-confidence insults cap cleanly at -3 (slow escalation via bonus=0.5)
        res_ins2, pts, _, _ = policy.apply(
            insult_eval,
            previous_mood=res_ins1.assistant_mood,
            current_affection=pts,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
            positive_streak=res_ins1.positive_streak,
            negative_streak=res_ins1.negative_streak,
        )
        self.assertEqual(res_ins2.affection_delta, -2)
        res_ins3, pts, _, _ = policy.apply(
            insult_eval,
            previous_mood=res_ins2.assistant_mood,
            current_affection=pts,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
            positive_streak=res_ins2.positive_streak,
            negative_streak=res_ins2.negative_streak,
        )
        self.assertEqual(res_ins3.affection_delta, -3)
        self.assertEqual(res_ins3.negative_streak, 3)

        # Scenario 5: Neutral chat gently decays negative_streak by 1 per turn instead of holding forever
        neutral_eval = EmotionEvaluation(
            emotion=EmotionType.NEUTRAL,
            emotion_intensity=0.60,
            user_attitude=UserAttitude.NEUTRAL,
            attitude_target=AttitudeTarget.UNCLEAR,
            intent="question",
            attitude_confidence=0.88,
            response_style=ResponseStyle.NEUTRAL_POLITE,
            is_informational=True,
        )
        res_neu, pts_after_neu, _, _ = policy.apply(
            neutral_eval,
            previous_mood=res_ins3.assistant_mood,
            current_affection=pts,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
            positive_streak=0,
            negative_streak=res_ins3.negative_streak,
        )
        self.assertEqual(res_neu.affection_delta, 0)
        self.assertEqual(pts_after_neu, pts)
        self.assertEqual(res_neu.negative_streak, 2)

        # Scenario 6: Low-confidence evaluation (< 0.80) never changes points or streak
        low_conf_eval = EmotionEvaluation(
            emotion=EmotionType.ANNOYED,
            emotion_intensity=0.60,
            user_attitude=UserAttitude.RUDE,
            attitude_target=AttitudeTarget.ASSISTANT,
            intent="chat",
            attitude_confidence=0.62,
            response_style=ResponseStyle.NEUTRAL_POLITE,
        )
        res_low, pts_after_low, _, _ = policy.apply(
            low_conf_eval,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=50,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
            positive_streak=3,
            negative_streak=1,
        )
        self.assertEqual(res_low.affection_delta, 0)
        self.assertEqual(pts_after_low, 50)
        self.assertEqual((res_low.positive_streak, res_low.negative_streak), (3, 1))

    def test_find_idle_animation_prefers_exact_idle_over_dwarf_idle(self):
        candidates = [
            "NEG/Angry.fbx",
            "NEU/Dwarf Idle.fbx",
            "NEU/Holding Idle.fbx",
            "NEU/Idle.fbx",
            "POS/Happy.fbx",
        ]
        self.assertEqual(AnimationSelector.find_idle_animation(candidates), "NEU/Idle.fbx")

    def test_container_exposes_two_layer_config_from_settings(self):
        container = Container()
        env_cfg = container.get_affection_config()
        self.assertEqual(
            env_cfg.attitude_confidence_threshold,
            container.config.affection_attitude_confidence_threshold,
        )
        self.assertEqual(env_cfg.friendly_delta, container.config.affection_friendly_delta)
        self.assertEqual(env_cfg.warm_delta, container.config.affection_warm_delta)
        self.assertEqual(env_cfg.rude_delta, container.config.affection_rude_delta)
        self.assertEqual(env_cfg.hostile_delta, container.config.affection_hostile_delta)
        self.assertEqual(env_cfg.negative_streak_decay, container.config.affection_negative_streak_decay)

    def test_mood_response_style_sync(self):
        policy = EmotionPolicy()
        self.assertEqual(
            policy.resolve_response_style(
                ResponseStyle.NEUTRAL_POLITE,
                RelationshipTier.NEUTRAL,
                EmotionType.ANNOYED,
                EmotionType.HAPPY,
            ),
            ResponseStyle.SHORT_COLD,
        )
        self.assertEqual(
            policy.resolve_response_style(
                ResponseStyle.FRIENDLY,
                RelationshipTier.WARM,
                EmotionType.ANNOYED,
                EmotionType.HAPPY,
            ),
            ResponseStyle.GUARDED,
        )
        self.assertEqual(
            policy.resolve_response_style(
                ResponseStyle.FRIENDLY,
                RelationshipTier.CLOSE,
                EmotionType.ANGRY,
                EmotionType.HAPPY,
            ),
            ResponseStyle.SHORT_COLD,
        )
        self.assertEqual(
            policy.resolve_response_style(
                ResponseStyle.CARING,
                RelationshipTier.WARM,
                EmotionType.HAPPY,
                EmotionType.HAPPY,
            ),
            ResponseStyle.FRIENDLY,
        )


class TestEmotionInertiaAndCooldownAcrossTurns(unittest.IsolatedAsyncioTestCase):
    async def test_multi_turn_inertia_after_insult_updates_prompt_and_blocks_pos(self):
        chat_model = FakeChatModel(recorded_batches=[])
        judge = SequenceJudgeService(
            [
                EmotionEvaluation(
                    emotion=EmotionType.ANGRY,
                    emotion_intensity=0.92,
                    user_attitude=UserAttitude.HOSTILE,
                    attitude_target=AttitudeTarget.ASSISTANT,
                    intent="insult",
                    attitude_confidence=0.95,
                    animation="NEG/Angry.fbx",
                    response_style=ResponseStyle.SHORT_COLD,
                ),
                EmotionEvaluation(
                    emotion=EmotionType.HAPPY,
                    emotion_intensity=0.85,
                    user_attitude=UserAttitude.FRIENDLY,
                    attitude_target=AttitudeTarget.ASSISTANT,
                    intent="praise",
                    attitude_confidence=0.88,
                    animation="POS/Happy.fbx",
                    response_style=ResponseStyle.FRIENDLY,
                ),
            ]
        )
        agent = LangGraphAgentService(
            judge_service=judge,
            llm_service=FakeLLMService(chat_model),
            animation_catalog=FakeCatalog(),
            emotion_policy=EmotionPolicy(
                PresentationPolicy(intensity_threshold=0.68, cooldown_turns=2)
            ),
            checkpointer=InMemorySaver(),
        )

        r1 = await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Ban do te qua")],
            thread_id="inertia-1",
            affection_points=55,
        )
        self.assertEqual(r1.assistant_mood, EmotionType.ANGRY)
        self.assertEqual(r1.emotion_evaluation.animation, "NEG/Angry.fbx")
        self.assertEqual(r1.affection_points, 53)

        r2 = await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Thoi ma, minh khen ban ne")],
            thread_id="inertia-1",
            affection_points=None,
        )
        self.assertEqual(judge.contexts[1].previous_mood, EmotionType.ANGRY)
        self.assertTrue(
            all(not anim.startswith("POS/") for anim in judge.contexts[1].available_animations)
        )
        self.assertEqual(r2.assistant_mood, EmotionType.ANNOYED)
        self.assertEqual(r2.emotion_evaluation.user_emotion, EmotionType.HAPPY)
        self.assertEqual(r2.emotion_evaluation.response_style, ResponseStyle.GUARDED)
        self.assertEqual(r2.emotion_evaluation.animation, "NEU/Idle.fbx")

        system_prompt_t2 = str(chat_model.recorded_batches[1][0].content)
        self.assertIn("assistant_mood): annoyed", system_prompt_t2)
        self.assertIn("user_emotion): happy", system_prompt_t2)
        self.assertIn("Thái độ tới Sora: friendly", system_prompt_t2)

    async def test_animation_cooldown_holds_idle_then_recovers(self):
        chat_model = FakeChatModel(recorded_batches=[])
        high_happy = EmotionEvaluation(
            emotion=EmotionType.HAPPY,
            emotion_intensity=0.91,
            user_attitude=UserAttitude.WARM,
            attitude_target=AttitudeTarget.ASSISTANT,
            intent="praise",
            attitude_confidence=0.90,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.FRIENDLY,
        )
        high_excited = EmotionEvaluation(
            emotion=EmotionType.EXCITED,
            emotion_intensity=0.93,
            user_attitude=UserAttitude.WARM,
            attitude_target=AttitudeTarget.ASSISTANT,
            intent="praise",
            attitude_confidence=0.92,
            animation="POS/Dance.fbx",
            response_style=ResponseStyle.ENTHUSIASTIC,
        )
        judge = SequenceJudgeService(
            [high_happy, high_excited, high_excited, high_excited]
        )
        agent = LangGraphAgentService(
            judge_service=judge,
            llm_service=FakeLLMService(chat_model),
            animation_catalog=FakeCatalog(),
            emotion_policy=EmotionPolicy(
                PresentationPolicy(intensity_threshold=0.68, cooldown_turns=2)
            ),
            checkpointer=InMemorySaver(),
        )

        t1 = await agent.run(
            [ChatMessage(role=ChatRole.USER, content="Vui qua!")],
            thread_id="cd-1",
            affection_points=65,
        )
        t2 = await agent.run(
            [ChatMessage(role=ChatRole.USER, content="Tuyet voi luon!")],
            thread_id="cd-1",
        )
        t3 = await agent.run(
            [ChatMessage(role=ChatRole.USER, content="Sieu dinh!")],
            thread_id="cd-1",
        )
        t4 = await agent.run(
            [ChatMessage(role=ChatRole.USER, content="Qua xuat sac!")],
            thread_id="cd-1",
        )

        self.assertEqual(t1.emotion_evaluation.animation, "POS/Happy.fbx")
        self.assertEqual(t2.emotion_evaluation.animation, "NEU/Idle.fbx")
        self.assertEqual(judge.contexts[1].available_animations, ["NEU/Idle.fbx"])
        self.assertEqual(t3.emotion_evaluation.animation, "NEU/Idle.fbx")
        self.assertEqual(t4.emotion_evaluation.animation, "POS/Dance.fbx")


if __name__ == "__main__":
    unittest.main()
