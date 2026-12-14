import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.domain.models.chat import ChatMessage, ChatRole
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    AttitudeAssessment,
    AttitudeTarget,
    EmotionType,
    JudgeContext,
    RelationshipTier,
    ResponseStyle,
    UserAttitude,
)
from src.infrastructure.judge.laya_judge_service import (
    LayaJudgeService,
    _enrich_user_message_for_judge,
)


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
    async def test_evaluate_maps_separated_emotion_and_attitude_outputs(self):
        fake_agent = FakeLayaAgent(
            response={
                "answers": {
                    "user_emotion": {
                        "type": "choice",
                        "choice": "happy",
                        "probabilities": {"happy": 0.87, "neutral": 0.13},
                        "answer_confidence": 0.87,
                    },
                    "user_attitude": {
                        "type": "choice",
                        "choice": "warm",
                        "probabilities": {
                            "hostile": 0.01,
                            "rude": 0.02,
                            "neutral": 0.07,
                            "critical": 0.0,
                            "friendly": 0.30,
                            "warm": 0.60,
                        },
                    },
                    "target": {
                        "type": "choice",
                        "choice": "assistant",
                    },
                    "intent": {
                        "type": "choice",
                        "choice": "praise",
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
        self.assertEqual(result.user_attitude, UserAttitude.WARM)
        self.assertEqual(result.attitude_target, AttitudeTarget.ASSISTANT)
        self.assertEqual(result.intent, "praise")
        self.assertAlmostEqual(result.attitude_confidence, 0.90)
        self.assertEqual(result.affection_delta, 2)
        self.assertEqual(result.response_style, ResponseStyle.FRIENDLY)
        self.assertEqual(result.animation, "POS/Happy.fbx")
        self.assertEqual(result.probabilities, {"happy": 0.87, "neutral": 0.13})

        sent_state, sent_questions = fake_agent.calls[0]
        self.assertEqual(len(sent_state["recent_history"]), 4)
        self.assertEqual(sent_questions["user_emotion"]["type"], "choice")
        self.assertEqual(sent_questions["user_attitude"]["type"], "choice")
        self.assertEqual(sent_questions["target"]["type"], "choice")
        self.assertEqual(sent_questions["intent"]["type"], "choice")

    async def test_evaluate_gates_external_problem_low_confidence_and_critical_to_zero(self):
        # 1. External problem venting with emotion=annoyed must NOT penalize affection
        vent_agent = FakeLayaAgent(
            response={
                "answers": {
                    "user_emotion": {
                        "type": "choice",
                        "choice": "annoyed",
                        "probabilities": {"annoyed": 0.85, "neutral": 0.15},
                    },
                    "user_attitude": {
                        "type": "choice",
                        "choice": "neutral",
                        "probabilities": {"neutral": 0.75, "rude": 0.15, "hostile": 0.05},
                    },
                    "target": {"type": "choice", "choice": "external_problem"},
                    "intent": {"type": "choice", "choice": "venting"},
                    "response_style": {"type": "choice", "choice": "caring"},
                }
            }
        )
        vent_svc = LayaJudgeService(model_id_or_path="convaiinnovations/laya", agent=vent_agent)
        vent_res = await vent_svc.evaluate(
            JudgeContext(
                user_message="Code mai khong chay, loi nay kho chiu that",
                available_animations=["POS/Happy.fbx", "NEU/Idle.fbx", "NEG/Sad.fbx"],
            )
        )
        self.assertEqual(vent_res.emotion, EmotionType.ANNOYED)
        self.assertEqual(vent_res.attitude_target, AttitudeTarget.EXTERNAL_PROBLEM)
        self.assertEqual(vent_res.affection_delta, 0)

        # 2. Low-confidence negative judgment toward assistant (< 0.80) -> delta == 0
        low_conf_agent = FakeLayaAgent(
            response={
                "answers": {
                    "user_emotion": {"type": "choice", "choice": "annoyed", "probabilities": {"annoyed": 0.7}},
                    "user_attitude": {
                        "type": "choice",
                        "choice": "rude",
                        "probabilities": {"rude": 0.42, "hostile": 0.15, "neutral": 0.43},
                    },
                    "target": {"type": "choice", "choice": "assistant"},
                    "intent": {"type": "choice", "choice": "feedback"},
                    "response_style": {"type": "choice", "choice": "neutral_polite"},
                }
            }
        )
        low_conf_svc = LayaJudgeService(model_id_or_path="convaiinnovations/laya", agent=low_conf_agent)
        low_conf_res = await low_conf_svc.evaluate(JudgeContext(user_message="Hoi dai dong"))
        self.assertLess(low_conf_res.attitude_confidence, 0.80)
        self.assertEqual(low_conf_res.affection_delta, 0)

        # 3. Critical feedback toward assistant -> delta == 0 even at high confidence
        critical_agent = FakeLayaAgent(
            response={
                "answers": {
                    "user_emotion": {"type": "choice", "choice": "curious", "probabilities": {"curious": 0.72}},
                    "user_attitude": {
                        "type": "choice",
                        "choice": "critical",
                        "probabilities": {"critical": 0.88, "neutral": 0.12},
                    },
                    "target": {"type": "choice", "choice": "assistant"},
                    "intent": {"type": "choice", "choice": "feedback"},
                    "response_style": {"type": "choice", "choice": "neutral_polite"},
                }
            }
        )
        crit_svc = LayaJudgeService(model_id_or_path="convaiinnovations/laya", agent=critical_agent)
        crit_res = await crit_svc.evaluate(
            JudgeContext(user_message="Ban giai thich cho nay hoi kho hieu, viet ngan lai di")
        )
        self.assertEqual(crit_res.user_attitude, UserAttitude.CRITICAL)
        self.assertEqual(crit_res.affection_delta, 0)

        # 4. High-confidence hostile attack toward assistant -> conservative -2 baseline + idle fallback on unknown anim
        hostile_agent = FakeLayaAgent(
            response={
                "answers": {
                    "user_emotion": {
                        "type": "choice",
                        "choice": "angry",
                        "probabilities": {"angry": 0.92},
                    },
                    "user_attitude": {
                        "type": "choice",
                        "choice": "hostile",
                        "probabilities": {"hostile": 0.58, "rude": 0.34, "neutral": 0.08},
                    },
                    "target": {"type": "choice", "choice": "assistant"},
                    "intent": {"type": "choice", "choice": "insult"},
                    "response_style": {"type": "choice", "choice": "short_cold"},
                    "animation": {"type": "choice", "choice": "INVALID/Clip.fbx"},
                }
            }
        )
        hostile_svc = LayaJudgeService(model_id_or_path="convaiinnovations/laya", agent=hostile_agent)
        hostile_res = await hostile_svc.evaluate(
            JudgeContext(
                user_message="May ngu qua",
                available_animations=["POS/Happy.fbx", "NEU/Idle.fbx", "NEG/Angry.fbx"],
            )
        )
        self.assertEqual(hostile_res.emotion, EmotionType.ANGRY)
        self.assertEqual(hostile_res.affection_delta, -2)
        self.assertEqual(hostile_res.response_style, ResponseStyle.SHORT_COLD)
        self.assertEqual(hostile_res.animation, "NEU/Idle.fbx")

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
        self.assertEqual(result.user_attitude, UserAttitude.NEUTRAL)
        self.assertEqual(result.attitude_target, AttitudeTarget.UNCLEAR)
        self.assertEqual(result.affection_delta, 0)
        self.assertEqual(result.animation, "NEU/Idle.fbx")
        self.assertEqual(result.response_style, ResponseStyle.NEUTRAL_POLITE)

    async def test_evaluate_skips_animation_question_when_catalog_empty(self):
        fake_agent = FakeLayaAgent(
            response={
                "answers": {
                    "user_emotion": {
                        "type": "choice",
                        "choice": "happy",
                        "probabilities": {"happy": 0.8},
                    },
                    "user_attitude": {"type": "choice", "choice": "friendly"},
                    "target": {"type": "choice", "choice": "assistant"},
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
        self.assertIn("user_emotion", questions)
        self.assertIn("user_attitude", questions)
        self.assertIn("target", questions)
        self.assertIn("intent", questions)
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
                    "user_emotion": {
                        "type": "choice",
                        "choice": "curious",
                        "probabilities": {"curious": 0.78},
                    },
                    "user_attitude": {"type": "choice", "choice": "neutral"},
                    "target": {"type": "choice", "choice": "unclear"},
                    "intent": {"type": "choice", "choice": "question"},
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
        self.assertEqual(result.intent, "question")
        self.assertEqual(result.animation, "NEU/Idle.fbx")
        self.assertEqual(result.affection_delta, 0)
        sent_state, sent_questions = fake_agent.calls[0]
        self.assertEqual(sent_state["previous_mood"], "neutral")
        self.assertNotIn("animation", sent_questions)

    def test_pragmatic_cues_distinguish_slang_praise_feedback_vent_and_insult(self):
        praise_enriched = _enrich_user_message_for_judge("Ui xịn quá trời ơi, khen bạn đó")
        self.assertIn("warm genuine praise", praise_enriched)
        feedback_enriched = _enrich_user_message_for_judge("Đoạn này giải thích hơi khó hiểu, viết ngắn hơn nha")
        self.assertIn("constructive feedback", feedback_enriched)
        vent_enriched = _enrich_user_message_for_judge("Chán ghê, code mãi không chạy")
        self.assertIn("external work or technical problem", vent_enriched)
        insult_enriched = _enrich_user_message_for_judge("Mày ngu quá sửa bug đi")
        self.assertIn("direct hostility", insult_enriched)

    def test_calculate_affection_delta_two_layer_gate_contract(self):
        cfg = AffectionPolicyConfig()
        self.assertEqual(
            cfg.calculate_affection_delta(
                AttitudeAssessment(label=UserAttitude.FRIENDLY, target=AttitudeTarget.ASSISTANT, confidence=0.85)
            ),
            1,
        )
        self.assertEqual(
            cfg.calculate_affection_delta(
                AttitudeAssessment(label=UserAttitude.WARM, target=AttitudeTarget.ASSISTANT, confidence=0.90)
            ),
            2,
        )
        self.assertEqual(
            cfg.calculate_affection_delta(
                AttitudeAssessment(label=UserAttitude.RUDE, target=AttitudeTarget.ASSISTANT, confidence=0.82)
            ),
            -1,
        )
        self.assertEqual(
            cfg.calculate_affection_delta(
                AttitudeAssessment(label=UserAttitude.HOSTILE, target=AttitudeTarget.ASSISTANT, confidence=0.95)
            ),
            -2,
        )
        self.assertEqual(
            cfg.calculate_affection_delta(
                AttitudeAssessment(label=UserAttitude.HOSTILE, target=AttitudeTarget.THIRD_PARTY, confidence=0.95)
            ),
            0,
        )
        self.assertEqual(
            cfg.calculate_affection_delta(
                AttitudeAssessment(label=UserAttitude.HOSTILE, target=AttitudeTarget.ASSISTANT, confidence=0.79)
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
