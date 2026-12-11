import sys
import unittest
from pathlib import Path
from typing import Any, AsyncIterator

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from src.agent.graph import LangGraphAgentService
from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.llm import BaseLLMService
from src.core.services.emotion_policy import AnimationSelector, EmotionPolicy
from src.di.container import Container
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    EmotionEvaluation,
    EmotionType,
    JudgeContext,
    RelationshipTier,
    ResponseStyle,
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


class TestEmotionPolicyAndInertia(unittest.TestCase):
    def test_emotional_inertia_prevents_angry_to_happy_jump(self):
        policy = EmotionPolicy()

        next_mood = policy.resolve_mood(
            previous_mood=EmotionType.ANGRY,
            user_emotion=EmotionType.HAPPY,
            affection_delta=2,
            emotion_intensity=0.85,
            new_tier=RelationshipTier.WARM,
        )
        self.assertEqual(next_mood, EmotionType.ANNOYED)

        after_big_apology = policy.resolve_mood(
            previous_mood=EmotionType.ANGRY,
            user_emotion=EmotionType.HAPPY,
            affection_delta=4,
            emotion_intensity=0.9,
            new_tier=RelationshipTier.WARM,
        )
        self.assertEqual(after_big_apology, EmotionType.NEUTRAL)

    def test_cold_tier_locks_positive_mood_style_and_animations(self):
        policy = EmotionPolicy(AnimationSelector(intensity_threshold=0.65, cooldown_turns=2))

        pre_filtered = policy.pre_filter_animations(
            available_animations=ALL_TEST_ANIMATIONS,
            tier=RelationshipTier.COLD,
            previous_mood=EmotionType.NEUTRAL,
            cooldown_remaining=0,
        )
        self.assertTrue(all(not anim.startswith("POS/") for anim in pre_filtered))
        self.assertIn("NEU/Idle.fbx", pre_filtered)

        neutral_pre_filtered = policy.pre_filter_animations(
            available_animations=ALL_TEST_ANIMATIONS,
            tier=RelationshipTier.NEUTRAL,
            previous_mood=EmotionType.NEUTRAL,
            cooldown_remaining=0,
        )
        self.assertIn("POS/Happy.fbx", neutral_pre_filtered)

        raw = EmotionEvaluation(
            emotion=EmotionType.EXCITED,
            emotion_intensity=0.95,
            affection_delta=3,
            animation="POS/Thankful.fbx",
            response_style=ResponseStyle.ENTHUSIASTIC,
        )
        gated, points, tier, _cooldown = policy.apply(
            evaluation=raw,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=10,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
        )
        self.assertEqual(points, 13)
        self.assertEqual(tier, RelationshipTier.COLD)
        self.assertEqual(gated.assistant_mood, EmotionType.NEUTRAL)
        self.assertEqual(gated.response_style, ResponseStyle.NEUTRAL_POLITE)
        self.assertEqual(gated.animation, "NEU/Idle.fbx")

    def test_idle_priority_on_informational_or_low_intensity_turns(self):
        policy = EmotionPolicy(AnimationSelector(intensity_threshold=0.68, cooldown_turns=2))

        info_eval = EmotionEvaluation(
            emotion=EmotionType.HAPPY,
            emotion_intensity=0.9,
            affection_delta=2,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.FRIENDLY,
            is_informational=True,
        )
        gated_info, _, _, cooldown_info = policy.apply(
            evaluation=info_eval,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=60,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
        )
        self.assertEqual(gated_info.animation, "NEU/Idle.fbx")
        self.assertEqual(cooldown_info, 0)

        low_intensity_eval = EmotionEvaluation(
            emotion=EmotionType.HAPPY,
            emotion_intensity=0.55,
            affection_delta=2,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.FRIENDLY,
            is_informational=False,
        )
        gated_low, _, _, cooldown_low = policy.apply(
            evaluation=low_intensity_eval,
            previous_mood=EmotionType.NEUTRAL,
            current_affection=60,
            cooldown_remaining=0,
            available_animations=ALL_TEST_ANIMATIONS,
        )
        self.assertEqual(gated_low.animation, "NEU/Idle.fbx")
        self.assertEqual(cooldown_low, 0)


class TestEmotionInertiaAndCooldownAcrossTurns(unittest.IsolatedAsyncioTestCase):
    async def test_multi_turn_inertia_after_insult_updates_prompt_and_blocks_pos(self):
        chat_model = FakeChatModel(recorded_batches=[])
        judge = SequenceJudgeService(
            [
                EmotionEvaluation(
                    emotion=EmotionType.ANGRY,
                    emotion_intensity=0.92,
                    affection_delta=-5,
                    animation="NEG/Angry.fbx",
                    response_style=ResponseStyle.SHORT_COLD,
                ),
                EmotionEvaluation(
                    emotion=EmotionType.HAPPY,
                    emotion_intensity=0.85,
                    affection_delta=2,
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
                AnimationSelector(intensity_threshold=0.68, cooldown_turns=2)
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
        self.assertEqual(r2.emotion_evaluation.response_style, ResponseStyle.NEUTRAL_POLITE)
        self.assertEqual(r2.emotion_evaluation.animation, "NEU/Idle.fbx")

        system_prompt_t2 = str(chat_model.recorded_batches[1][0].content)
        self.assertIn("assistant_mood): annoyed", system_prompt_t2)
        self.assertIn("user_emotion): happy", system_prompt_t2)

    async def test_animation_cooldown_holds_idle_then_recovers(self):
        chat_model = FakeChatModel(recorded_batches=[])
        high_happy = EmotionEvaluation(
            emotion=EmotionType.HAPPY,
            emotion_intensity=0.91,
            affection_delta=3,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.FRIENDLY,
        )
        high_excited = EmotionEvaluation(
            emotion=EmotionType.EXCITED,
            emotion_intensity=0.93,
            affection_delta=3,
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
                AnimationSelector(intensity_threshold=0.68, cooldown_turns=2)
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

    def test_find_idle_animation_prefers_exact_idle_over_dwarf_idle(self):
        candidates = [
            "NEG/Angry.fbx",
            "NEU/Dwarf Idle.fbx",
            "NEU/Holding Idle.fbx",
            "NEU/Idle.fbx",
            "POS/Happy.fbx",
        ]
        self.assertEqual(AnimationSelector.find_idle_animation(candidates), "NEU/Idle.fbx")

    def test_asymmetric_affection_config_and_custom_bounds(self):
        strict_cfg = AffectionPolicyConfig(
            min_points=0,
            max_points=100,
            initial_points=50,
            tier_cold_max=20,
            tier_neutral_max=55,
            tier_warm_max=85,
            neutral_score=2.0,
            positive_scale=1.5,
            positive_max_delta=3,
            negative_scale=3.0,
            negative_max_delta=8,
            angry_penalty_extra=2,
            annoyed_penalty_extra=1,
        )
        # Positive is capped strictly (+3 max) even on top score 4.0
        self.assertEqual(strict_cfg.compute_delta(4.0, EmotionType.HAPPY), 3)
        self.assertEqual(strict_cfg.compute_delta(2.0, EmotionType.NEUTRAL), 0)
        # Negative penalizes significantly harder, plus extra penalty for angry/annoyed
        self.assertEqual(strict_cfg.compute_delta(1.0, EmotionType.ANNOYED), -4)
        self.assertEqual(strict_cfg.compute_delta(0.0, EmotionType.ANGRY), -8)
        self.assertEqual(strict_cfg.compute_delta(2.0, EmotionType.ANGRY), -2)

        # Custom tier thresholds apply dynamically without hardcoded 25/50/75
        self.assertEqual(strict_cfg.tier_for(19), RelationshipTier.COLD)
        self.assertEqual(strict_cfg.tier_for(54), RelationshipTier.NEUTRAL)
        self.assertEqual(strict_cfg.tier_for(84), RelationshipTier.WARM)
        self.assertEqual(strict_cfg.tier_for(85), RelationshipTier.CLOSE)

        container = Container()
        env_cfg = container.get_affection_config()
        self.assertEqual(env_cfg.positive_max_delta, container.config.affection_positive_max_delta)
        self.assertEqual(env_cfg.negative_max_delta, container.config.affection_negative_max_delta)
        self.assertEqual(env_cfg.angry_penalty_extra, container.config.affection_angry_penalty_extra)


if __name__ == "__main__":
    unittest.main()
