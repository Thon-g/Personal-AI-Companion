import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from src.core.interfaces.llm import BaseLLMService
from src.core.use_cases.chat_use_case import ChatUseCase
from src.di.container import get_chat_use_case
from src.domain.models.chat import LLMResponse
from src.main import app


class TestChatAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_health_check(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_chat_status(self):
        response = self.client.get("/api/chat/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("provider", data)
        self.assertIn("model", data)
        self.assertEqual(data["status"], "configured")

    def test_generate_endpoint_with_mock(self):
        mock_llm_service = AsyncMock(spec=BaseLLMService)
        mock_llm_service.generate.return_value = LLMResponse(
            content="Xin chao tu mock LLM",
            model="mock-model",
            provider="mock-provider",
            metadata={},
        )
        app.dependency_overrides[get_chat_use_case] = lambda: ChatUseCase(
            llm_service=mock_llm_service
        )

        payload = {"messages": [{"role": "user", "content": "Xin chao"}]}
        response = self.client.post("/api/chat/generate", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["content"], "Xin chao tu mock LLM")
        self.assertEqual(data["model"], "mock-model")
        self.assertEqual(data["provider"], "mock-provider")

    def test_stream_endpoint_with_mock(self):
        async def fake_stream(_messages):
            for token in ["Xin ", "chao", "!"]:
                yield token

        mock_llm_service = AsyncMock(spec=BaseLLMService)
        mock_llm_service.stream = fake_stream
        app.dependency_overrides[get_chat_use_case] = lambda: ChatUseCase(
            llm_service=mock_llm_service
        )

        payload = {"messages": [{"role": "user", "content": "Xin chao"}]}
        response = self.client.post("/api/chat/stream", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "Xin chao!")


if __name__ == "__main__":
    unittest.main()
