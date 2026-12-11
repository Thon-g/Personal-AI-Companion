import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from src.core.interfaces.agent import BaseAgentService
from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.use_cases.agent_use_case import AgentUseCase
from src.di.container import get_agent_use_case, get_animation_catalog
from src.domain.models.assistant import (
    AgentResponse,
    AgentStreamEvent,
    EmotionEvaluation,
    EmotionType,
    RelationshipTier,
    ResponseStyle,
)
from src.main import app


class TestAgentAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_agent_chat_endpoint_returns_evaluation(self):
        mock_agent = AsyncMock(spec=BaseAgentService)
        mock_agent.run.return_value = AgentResponse(
            content="Xin chao ban, minh la Sora!",
            model="qwen3:4b",
            provider="ollama",
            thread_id="thread-1",
            affection_points=53,
            relationship_tier=RelationshipTier.WARM,
            emotion_evaluation=EmotionEvaluation(
                emotion=EmotionType.HAPPY,
                emotion_intensity=0.91,
                affection_delta=3,
                animation="POS/Happy.fbx",
                response_style=ResponseStyle.FRIENDLY,
                probabilities={"happy": 0.91},
            ),
        )
        app.dependency_overrides[get_agent_use_case] = lambda: AgentUseCase(
            agent_service=mock_agent
        )

        payload = {
            "messages": [{"role": "user", "content": "Xin chao Sora"}],
            "thread_id": "thread-1",
            "affection_points": 50,
        }
        response = self.client.post("/api/agent/chat", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["content"], "Xin chao ban, minh la Sora!")
        self.assertEqual(data["assistant_mood"], "neutral")
        self.assertEqual(data["affection_points"], 53)
        self.assertEqual(data["relationship_tier"], "warm")
        self.assertEqual(data["emotion_evaluation"]["emotion"], "happy")
        self.assertEqual(data["emotion_evaluation"]["user_emotion"], "happy")
        self.assertEqual(data["emotion_evaluation"]["assistant_mood"], "neutral")
        self.assertEqual(data["emotion_evaluation"]["animation"], "POS/Happy.fbx")

    def test_agent_chat_maps_connection_error_to_503(self):
        mock_agent = AsyncMock(spec=BaseAgentService)
        mock_agent.run.side_effect = ConnectionError("Ollama unreachable")
        app.dependency_overrides[get_agent_use_case] = lambda: AgentUseCase(
            agent_service=mock_agent
        )

        payload = {"messages": [{"role": "user", "content": "Xin chao"}]}
        response = self.client.post("/api/agent/chat", json=payload)

        self.assertEqual(response.status_code, 503)
        self.assertIn("Ollama unreachable", response.json()["detail"])

    def test_agent_chat_maps_blank_thread_id_to_400(self):
        mock_agent = AsyncMock(spec=BaseAgentService)
        app.dependency_overrides[get_agent_use_case] = lambda: AgentUseCase(
            agent_service=mock_agent
        )

        payload = {
            "messages": [{"role": "user", "content": "Xin chao"}],
            "thread_id": "   ",
        }
        response = self.client.post("/api/agent/chat", json=payload)

        self.assertEqual(response.status_code, 400)

    def test_agent_stream_endpoint_emits_sse_events(self):
        async def fake_stream(messages, thread_id="default", affection_points=50):
            yield AgentStreamEvent(
                event="emotion_update",
                data={"emotion": "happy", "affection_points": 52},
            )
            yield AgentStreamEvent(
                event="play_animation",
                data={"animation": "POS/Happy.fbx"},
            )
            yield AgentStreamEvent(
                event="text_chunk",
                data={"content": "Chao ban!"},
            )
            yield AgentStreamEvent(
                event="done",
                data={"thread_id": thread_id, "content": "Chao ban!"},
            )

        mock_agent = AsyncMock(spec=BaseAgentService)
        mock_agent.stream = fake_stream
        app.dependency_overrides[get_agent_use_case] = lambda: AgentUseCase(
            agent_service=mock_agent
        )

        payload = {
            "messages": [{"role": "user", "content": "Chao"}],
            "thread_id": "sse-1",
            "affection_points": 50,
        }
        response = self.client.post("/api/agent/stream", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertIn("event: emotion_update", response.text)
        self.assertIn("event: play_animation", response.text)
        self.assertIn("event: text_chunk", response.text)
        self.assertIn(json.dumps({"content": "Chao ban!"}), response.text)
        self.assertIn("event: done", response.text)

    def test_agent_stream_maps_blank_thread_id_to_400(self):
        mock_agent = AsyncMock(spec=BaseAgentService)
        app.dependency_overrides[get_agent_use_case] = lambda: AgentUseCase(
            agent_service=mock_agent
        )

        payload = {
            "messages": [{"role": "user", "content": "Chao"}],
            "thread_id": "   ",
        }
        response = self.client.post("/api/agent/stream", json=payload)

        self.assertEqual(response.status_code, 400)

    def test_delete_agent_thread_endpoint(self):
        mock_agent = AsyncMock(spec=BaseAgentService)
        app.dependency_overrides[get_agent_use_case] = lambda: AgentUseCase(
            agent_service=mock_agent
        )

        response = self.client.delete("/api/agent/threads/session-1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"deleted": True, "thread_id": "session-1"})
        mock_agent.reset_thread.assert_awaited_once_with("session-1")

    def test_get_agent_config_returns_providers_and_animations(self):
        class FakeCatalog(BaseAnimationCatalog):
            def list_animations(self) -> list[str]:
                return ["NEU/Idle.fbx", "POS/Happy.fbx"]

        app.dependency_overrides[get_animation_catalog] = lambda: FakeCatalog()
        response = self.client.get("/api/agent/config")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn(data["active_provider"], {"gemini", "ollama"})
        self.assertEqual(data["animations"], ["NEU/Idle.fbx", "POS/Happy.fbx"])
        self.assertEqual({item["id"] for item in data["providers"]}, {"gemini", "ollama"})

    def test_get_animation_file_blocks_path_traversal(self):
        class DirCatalog(BaseAnimationCatalog):
            animations_dir = Path(__file__).resolve().parent

            def list_animations(self) -> list[str]:
                return []

        app.dependency_overrides[get_animation_catalog] = lambda: DirCatalog()
        response = self.client.get("/api/agent/animations/file/..%2F.env")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
