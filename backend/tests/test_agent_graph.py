import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from src.agent.graph import LangGraphAgentService
from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.llm import BaseLLMService
from src.domain.models.chat import ChatMessage, ChatRole, LLMResponse
from src.domain.models.assistant import (
    EmotionEvaluation,
    EmotionType,
    JudgeContext,
    RelationshipTier,
    ResponseStyle,
)


class FakeChatModel(BaseChatModel):
    model: str = "fake-assistant-llm"
    tokens: list[str] = ["Chao ", "ban ", "nhe!"]
    recorded_messages: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_messages.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="".join(self.tokens)))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_messages.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="".join(self.tokens)))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.recorded_messages.append(list(messages))
        for token in self.tokens:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager is not None:
                await run_manager.on_llm_new_token(token, chunk=chunk)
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


class FakeJudgeService(BaseJudgeService):
    def __init__(self, evaluation: EmotionEvaluation):
        self._evaluation = evaluation
        self.contexts: list[JudgeContext] = []

    async def evaluate(self, context: JudgeContext) -> EmotionEvaluation:
        self.contexts.append(context)
        return self._evaluation


class FakeAnimationCatalog(BaseAnimationCatalog):
    def __init__(self, animations: list[str]):
        self._animations = animations

    def list_animations(self) -> list[str]:
        return list(self._animations)


class TestAgentGraph(unittest.IsolatedAsyncioTestCase):
    async def test_run_executes_judge_then_chat_and_transitions_tier(self):
        evaluation = EmotionEvaluation(
            emotion=EmotionType.HAPPY,
            emotion_intensity=0.9,
            affection_delta=4,
            animation="POS/Happy.fbx",
            response_style=ResponseStyle.FRIENDLY,
            probabilities={"happy": 0.9},
        )
        judge_service = FakeJudgeService(evaluation)
        animation_catalog = FakeAnimationCatalog(["POS/Happy.fbx", "NEU/Idle.fbx"])
        chat_model = FakeChatModel()
        agent = LangGraphAgentService(
            judge_service=judge_service,
            llm_service=FakeLLMService(chat_model),
            animation_catalog=animation_catalog,
            provider_name="ollama",
            model_name="qwen3:4b",
        )

        result = await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Chao Sora!")],
            thread_id="session-1",
            affection_points=48,
        )

        self.assertEqual(
            judge_service.contexts[0].available_animations,
            ["POS/Happy.fbx", "NEU/Idle.fbx"],
        )

        self.assertEqual(result.content, "Chao ban nhe!")
        self.assertEqual(result.affection_points, 52)
        self.assertEqual(result.relationship_tier, RelationshipTier.WARM)
        self.assertEqual(result.emotion_evaluation.emotion, EmotionType.HAPPY)
        self.assertEqual(result.emotion_evaluation.animation, "POS/Happy.fbx")
        self.assertEqual(result.provider, "ollama")
        self.assertEqual(result.model, "qwen3:4b")

        sent_to_chat = chat_model.recorded_messages[0]
        self.assertIsInstance(sent_to_chat[0], SystemMessage)
        self.assertIn("warm", sent_to_chat[0].content)
        self.assertIn("52/100", sent_to_chat[0].content)

    async def test_run_clamps_affection_at_bounds(self):
        high_eval = EmotionEvaluation(
            emotion=EmotionType.EXCITED,
            emotion_intensity=0.95,
            affection_delta=5,
            animation="POS/Excited.fbx",
            response_style=ResponseStyle.ENTHUSIASTIC,
        )
        low_eval = EmotionEvaluation(
            emotion=EmotionType.ANGRY,
            emotion_intensity=0.95,
            affection_delta=-5,
            animation="NEG/Angry.fbx",
            response_style=ResponseStyle.SHORT_COLD,
        )

        high_agent = LangGraphAgentService(
            judge_service=FakeJudgeService(high_eval),
            llm_service=FakeLLMService(FakeChatModel()),
        )
        low_agent = LangGraphAgentService(
            judge_service=FakeJudgeService(low_eval),
            llm_service=FakeLLMService(FakeChatModel()),
        )

        high_res = await high_agent.run(
            [ChatMessage(role=ChatRole.USER, content="Tuyet voi")],
            affection_points=98,
        )
        low_res = await low_agent.run(
            [ChatMessage(role=ChatRole.USER, content="Te qua")],
            affection_points=2,
        )

        self.assertEqual(high_res.affection_points, 100)
        self.assertEqual(high_res.relationship_tier, RelationshipTier.CLOSE)
        self.assertEqual(low_res.affection_points, 0)
        self.assertEqual(low_res.relationship_tier, RelationshipTier.COLD)

    async def test_stream_emits_emotion_animation_chunks_and_done(self):
        evaluation = EmotionEvaluation(
            emotion=EmotionType.CURIOUS,
            emotion_intensity=0.82,
            affection_delta=2,
            animation="NEU/Thinking.fbx",
            response_style=ResponseStyle.FRIENDLY,
        )
        agent = LangGraphAgentService(
            judge_service=FakeJudgeService(evaluation),
            llm_service=FakeLLMService(FakeChatModel()),
        )

        events = [
            ev
            async for ev in agent.stream(
                [ChatMessage(role=ChatRole.USER, content="Hom nay the nao?")],
                thread_id="s-stream",
                affection_points=50,
            )
        ]

        event_names = [ev.event for ev in events]
        self.assertEqual(event_names[0], "emotion_update")
        self.assertEqual(event_names[1], "play_animation")
        self.assertEqual(event_names[-1], "done")
        self.assertIn("text_chunk", event_names)

        chunk_text = "".join(
            ev.data["content"] for ev in events if ev.event == "text_chunk"
        )
        self.assertEqual(chunk_text, "Chao ban nhe!")
        self.assertEqual(events[-1].data["content"], "Chao ban nhe!")
        self.assertEqual(events[-1].data["affection_points"], 52)

    async def test_chat_node_falls_back_to_persona_example_when_missing(self):
        from src.agent.nodes.chat_node import ChatNode

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("src.agent.nodes.chat_node.DEFAULT_PROMPTS_DIR", Path(tmp_dir)):
                node = ChatNode(llm_service=FakeLLMService(FakeChatModel()))
        prepared = node._prepare_messages(
            {
                "messages": [],
                "relationship_tier": "warm",
                "affection_points": 52,
                "affection_delta": 2,
                "positive_streak": 1,
                "negative_streak": 0,
                "assistant_mood": "happy",
                "user_emotion": "happy",
                "user_attitude": "warm",
                "attitude_target": "assistant",
                "emotion_intensity": 0.9,
                "response_style": "friendly",
                "recalled_context": "",
            }
        )
        prompt_text = str(prepared[0].content)
        self.assertIn("warm (52/100", prompt_text)
        self.assertIn("assistant_mood): happy", prompt_text)
        self.assertIn("Thái độ tới Sora: warm", prompt_text)

    async def test_chat_node_loads_modular_prompts_in_order_and_preserves_braces(self):
        from src.agent.nodes.chat_node import ChatNode

        with tempfile.TemporaryDirectory() as tmp_dir:
            prompts_dir = Path(tmp_dir)
            (prompts_dir / "persona.txt").write_text("SEC_1_PERSONA", encoding="utf-8")
            (prompts_dir / "tts_style.txt").write_text(
                'SEC_2_TTS literal {} {"k": "v"} {unknown}', encoding="utf-8"
            )
            # english_coach.txt intentionally omitted to verify missing files are skipped
            (prompts_dir / "context_tools.txt").write_text("SEC_4_TOOLS", encoding="utf-8")
            (prompts_dir / "emotion_rules.txt").write_text("SEC_5_EMOTION", encoding="utf-8")
            (prompts_dir / "runtime_state.txt").write_text(
                "SEC_6_STATE {relationship_tier} {affection_delta:+d} {recalled_context}",
                encoding="utf-8",
            )
            (prompts_dir / "persona.example.txt").write_text(
                "SHOULD_NOT_LOAD_EXAMPLE", encoding="utf-8"
            )

            with patch("src.agent.nodes.chat_node.DEFAULT_PROMPTS_DIR", prompts_dir):
                node = ChatNode(llm_service=FakeLLMService(FakeChatModel()))

        prepared = node._prepare_messages(
            {
                "messages": [],
                "relationship_tier": "close",
                "affection_delta": 3,
                "recalled_context": "dict {'x': 1}",
            }
        )
        prompt_text = str(prepared[0].content)
        expected_markers = [
            "SEC_1_PERSONA",
            'SEC_2_TTS literal {} {"k": "v"} {unknown}',
            "SEC_4_TOOLS",
            "SEC_5_EMOTION",
            "SEC_6_STATE close +3 dict {'x': 1}",
        ]
        positions = [prompt_text.index(marker) for marker in expected_markers]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("SHOULD_NOT_LOAD_EXAMPLE", prompt_text)

    async def test_chat_node_uses_explicit_prompt_path_only(self):
        from src.agent.nodes.chat_node import ChatNode

        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            prompts_dir = base / "prompts"
            prompts_dir.mkdir()
            (prompts_dir / "persona.txt").write_text("MODULAR_PERSONA", encoding="utf-8")
            (prompts_dir / "tts_style.txt").write_text("MODULAR_TTS", encoding="utf-8")
            custom_path = base / "custom_prompt.txt"
            custom_path.write_text(
                "CUSTOM_ONLY {assistant_mood} {affection_delta:+d}",
                encoding="utf-8",
            )

            with patch("src.agent.nodes.chat_node.DEFAULT_PROMPTS_DIR", prompts_dir):
                node = ChatNode(
                    llm_service=FakeLLMService(FakeChatModel()),
                    prompt_path=custom_path,
                )

        prepared = node._prepare_messages(
            {
                "messages": [],
                "assistant_mood": "curious",
                "affection_delta": -1,
            }
        )
        prompt_text = str(prepared[0].content)
        self.assertEqual(prompt_text, "CUSTOM_ONLY curious -1")
        self.assertNotIn("MODULAR_PERSONA", prompt_text)
        self.assertNotIn("MODULAR_TTS", prompt_text)


if __name__ == "__main__":
    unittest.main()
