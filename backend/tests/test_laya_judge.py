import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.domain.models.chat import ChatMessage, ChatRole
from src.domain.models.assistant import (
    EmotionType,
    JudgeContext,
    RelationshipTier,
    ResponseStyle,
)
from src.infrastructure.judge.laya_judge_service import LayaJudgeService


class FakeLayaAgent:
    def __init__(self, response: dict | None = None, error: Exception | None = None):
        self.response = response or {}
        self.error = error
        self.calls: list[tuple[dict, dict]] = []
        self.warmed_up = False

    def predict(self, state: dict, questions: dict) -> dict:
        self.calls.append((state, questions))
        if self.error is not None:
            raise self.error
        return self.response

    def warmup(self) -> float:
        self.warmed_up = True
        return 0.01


class TestLayaJudgeService(unittest.IsolatedAsyncioTestCase):
    async def test_evaluate_maps_laya_choice_and_score_outputs(self):
        fake_agent = FakeLayaAgent(
            response={
                "answers": {
                    "emotion": {
                        "type": "choice",
                        "choice": "happy",
                        "probabilities": {"happy": 0.87, "neutral": 0.13},
                        "answer_confidence": 0.87,
                    },
                    "affection_impact": {
                        "type": "score",
                        "score": 3.6,
                    },
                    "response_style": {
                        "type": "choice",
                        "choice": "friendly",
                    },
                    "animation": {
                        "type": "choice",
                        "choice": "POS/Happy.fbx",
                    },
                }
            }
        )
        service = LayaJudgeService(
            model_id_or_path="convaiinnovations/laya",
            subfolder="multilingual",
            agent=fake_agent,
        )
        history = [
            ChatMessage(role=ChatRole.USER, content=f"msg {i}") for i in range(6)
        ]
        context = JudgeContext(
            user_message="Hom nay ban de thuong lam!",
            recent_history=history,
            affection_points=52,
            relationship_tier=RelationshipTier.WARM,
            available_animations=["POS/Happy.fbx", "NEU/Idle.fbx", "NEG/Sad.fbx"],
        )

        result = await service.evaluate(context)

        self.assertEqual(result.emotion, EmotionType.HAPPY)
        self.assertAlmostEqual(result.emotion_intensity, 0.87)
        self.assertEqual(result.affection_delta, 2)
        self.assertEqual(result.response_style, ResponseStyle.FRIENDLY)
        self.assertEqual(result.animation, "POS/Happy.fbx")
        self.assertEqual(result.probabilities, {"happy": 0.87, "neutral": 0.13})

        sent_state, sent_questions = fake_agent.calls[0]
        self.assertEqual(len(sent_state["recent_history"]), 4)
        self.assertEqual(sent_questions["emotion"]["type"], "choice")
        self.assertEqual(sent_questions["affection_impact"]["type"], "score")
        self.assertIsInstance(sent_questions["affection_impact"]["criteria"], list)

    async def test_evaluate_clamps_score_and_falls_back_unknown_animation(self):
        fake_agent = FakeLayaAgent(
            response={
                "answers": {
                    "emotion": {
                        "type": "choice",
                        "choice": "angry",
                        "probabilities": {"angry": 0.92},
                    },
                    "affection_impact": {"type": "score", "score": 0.0},
                    "response_style": {"type": "choice", "choice": "short_cold"},
                    "animation": {"type": "choice", "choice": "INVALID/Clip.fbx"},
                }
            }
        )
        service = LayaJudgeService(
            model_id_or_path="convaiinnovations/laya",
            agent=fake_agent,
        )
        context = JudgeContext(
            user_message="Kho chiu that su",
            affection_points=30,
            relationship_tier=RelationshipTier.NEUTRAL,
            available_animations=["POS/Happy.fbx", "NEU/Idle.fbx", "NEG/Angry.fbx"],
        )

        result = await service.evaluate(context)

        self.assertEqual(result.emotion, EmotionType.ANGRY)
        self.assertEqual(result.affection_delta, -8)
        self.assertEqual(result.response_style, ResponseStyle.SHORT_COLD)
        self.assertEqual(result.animation, "NEU/Idle.fbx")

    async def test_evaluate_returns_neutral_fallback_on_error(self):
        fake_agent = FakeLayaAgent(error=RuntimeError("inference boom"))
        service = LayaJudgeService(
            model_id_or_path="convaiinnovations/laya",
            agent=fake_agent,
        )
        context = JudgeContext(
            user_message="Xin chao",
            available_animations=["POS/Happy.fbx", "NEU/Idle.fbx"],
        )

        result = await service.evaluate(context)

        self.assertEqual(result.emotion, EmotionType.NEUTRAL)
        self.assertEqual(result.affection_delta, 0)
        self.assertEqual(result.animation, "NEU/Idle.fbx")
        self.assertEqual(result.response_style, ResponseStyle.NEUTRAL_POLITE)

    async def test_evaluate_skips_animation_question_when_catalog_empty(self):
        fake_agent = FakeLayaAgent(
            response={
                "answers": {
                    "emotion": {
                        "type": "choice",
                        "choice": "happy",
                        "probabilities": {"happy": 0.8},
                    },
                    "affection_impact": {"type": "score", "score": 3.0},
                    "response_style": {"type": "choice", "choice": "friendly"},
                }
            }
        )
        service = LayaJudgeService(
            model_id_or_path="convaiinnovations/laya",
            agent=fake_agent,
        )
        context = JudgeContext(user_message="Xin chao", available_animations=[])

        result = await service.evaluate(context)

        self.assertEqual(result.animation, "")
        _, sent_questions = fake_agent.calls[0]
        self.assertNotIn("animation", sent_questions)

    async def test_warmup_invokes_agent_warmup(self):
        fake_agent = FakeLayaAgent()
        service = LayaJudgeService(
            model_id_or_path="convaiinnovations/laya",
            agent=fake_agent,
        )
        await service.warmup()
        self.assertTrue(fake_agent.warmed_up)

    def test_build_payload_passes_real_laya_question_validation(self):
        import laya

        service = LayaJudgeService(
            model_id_or_path="convaiinnovations/laya",
            subfolder="multilingual",
        )
        context = JudgeContext(
            user_message="Hom nay troi dep qua",
            available_animations=["POS/CheerfulWave.fbx", "NEU/Idle.vrma"],
        )
        _state, questions, _animations = service._build_payload(context)
        self.assertIn("animation", questions)
        for qid, qdef in questions.items():
            laya.Agent._check_question(qid, qdef)

        empty_context = JudgeContext(user_message="Hom nay troi dep qua")
        _state2, empty_questions, _anims2 = service._build_payload(empty_context)
        self.assertNotIn("animation", empty_questions)

    async def test_score_importance_normalizes_laya_score(self):
        fake_agent = FakeLayaAgent(
            response={"answers": {"importance": {"type": "score", "score": 3.2}}}
        )
        service = LayaJudgeService(
            model_id_or_path="convaiinnovations/laya",
            agent=fake_agent,
        )
        importance = await service.score_importance("Nguoi dung thich ca phe sua da")
        self.assertAlmostEqual(importance, 0.8)

    async def test_evaluate_parses_is_informational_and_single_animation_fast_path(self):
        fake_agent = FakeLayaAgent(
            response={
                "answers": {
                    "emotion": {
                        "type": "choice",
                        "choice": "curious",
                        "probabilities": {"curious": 0.78},
                    },
                    "affection_impact": {"type": "score", "score": 2.0},
                    "response_style": {"type": "choice", "choice": "neutral_polite"},
                    "is_informational": {"type": "noul", "noul": 0.88},
                }
            }
        )
        service = LayaJudgeService(
            model_id_or_path="convaiinnovations/laya",
            agent=fake_agent,
        )
        context = JudgeContext(
            user_message="Python 3.12 co gi moi?",
            previous_mood=EmotionType.NEUTRAL,
            available_animations=["NEU/Idle.fbx"],
        )

        result = await service.evaluate(context)
        self.assertTrue(result.is_informational)
        self.assertEqual(result.animation, "NEU/Idle.fbx")
        sent_state, sent_questions = fake_agent.calls[0]
        self.assertEqual(sent_state["previous_mood"], "neutral")
        self.assertNotIn("animation", sent_questions)


if __name__ == "__main__":
    unittest.main()
