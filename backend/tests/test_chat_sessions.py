import asyncio
from datetime import datetime, timezone
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from aiortc import RTCPeerConnection
from fastapi.testclient import TestClient

from src.core.interfaces.agent import BaseAgentService
from src.core.interfaces.speech import BaseSTTService, BaseTTSService, BaseVADService
from src.core.use_cases.agent_use_case import AgentUseCase
from src.core.use_cases.chat_session_use_case import (
    DEFAULT_SESSION_TITLE,
    ChatSessionUseCase,
    build_session_title,
)
from src.di.container import get_agent_use_case, get_chat_session_use_case
from src.domain.models.assistant import (
    AgentStreamEvent,
    EmotionEvaluation,
    EmotionType,
    RelationshipTier,
    ResponseStyle,
)
from src.domain.models.chat import ChatMessage, ChatRole
from src.domain.models.chat_session import (
    ChatMessageMetadata,
    ChatMessageSender,
    ChatSessionStatus,
)
from src.domain.models.speech import (
    AudioChunk,
    TranscriptionResult,
    TTSSynthesisRequest,
    VoiceSessionConfig,
)
from src.infrastructure.db.postgres_chat_session_repository import (
    InMemoryChatSessionRepository,
    PostgresChatSessionRepository,
)
from src.infrastructure.realtime.audio_track import PCMStreamAudioTrack
from src.infrastructure.realtime.webrtc_voice_manager import VoiceSession
from src.infrastructure.speech.folder_voice_reference_catalog import (
    FolderVoiceReferenceCatalog,
)
from src.main import app


class TestChatSessionUseCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.repo = InMemoryChatSessionRepository()
        self.reset_calls: list[str] = []

        async def fake_reset(sid: str) -> None:
            self.reset_calls.append(sid)

        self.use_case = ChatSessionUseCase(
            session_repository=self.repo,
            message_repository=self.repo,
            reset_thread_fn=fake_reset,
            initial_affection_points=50,
        )

    def test_build_session_title(self):
        self.assertEqual(build_session_title("   \n\t  "), DEFAULT_SESSION_TITLE)
        self.assertEqual(build_session_title("Chào   Sora\nhôm nay"), "Chào Sora hôm nay")
        long_msg = "Hãy tóm tắt cho tôi lộ trình học Spring Boot và PostgreSQL trong 4 tuần"
        title = build_session_title(long_msg, max_length=50)
        self.assertLessEqual(len(title), 50)
        self.assertTrue(title.endswith("..."))

    async def test_record_turn_auto_title_and_preserve_custom_title(self):
        created = await self.use_case.create_session()
        self.assertEqual(created.title, DEFAULT_SESSION_TITLE)

        sess1, (u1, a1) = await self.use_case.record_turn(
            session_id=created.session_id,
            user_text="Giới thiệu nhanh về Clean Architecture giúp mình nhé",
            assistant_text="Clean Architecture tách biệt tầng domain và hạ tầng.",
            metadata=ChatMessageMetadata(
                assistant_mood="happy",
                user_emotion="curious",
                emotion_intensity=0.72,
                affection_delta=2,
                affection_points=52,
                relationship_tier="warm",
                animation="POS/Happy.fbx",
                source="text",
            ),
        )
        self.assertNotEqual(sess1.title, DEFAULT_SESSION_TITLE)
        self.assertLessEqual(len(sess1.title), 50)
        self.assertEqual(sess1.last_mood, "happy")
        self.assertEqual(sess1.affection_points, 52)
        self.assertEqual(sess1.message_count, 2)
        self.assertEqual(u1.sender_type, ChatMessageSender.USER)
        self.assertEqual(a1.sender_type, ChatMessageSender.ASSISTANT)

        renamed = await self.use_case.update_session(
            created.session_id,
            title="Kiến trúc phần mềm",
            status=ChatSessionStatus.ACTIVE,
        )
        self.assertEqual(renamed.title, "Kiến trúc phần mềm")

        sess2, _ = await self.use_case.record_turn(
            session_id=created.session_id,
            user_text="Còn Dependency Injection thì sao?",
            assistant_text="DI giúp đảo ngược phụ thuộc qua constructor.",
            metadata=ChatMessageMetadata(
                assistant_mood="curious",
                affection_points=54,
                relationship_tier="warm",
                source="voice",
            ),
        )
        self.assertEqual(sess2.title, "Kiến trúc phần mềm")
        self.assertEqual(sess2.last_mood, "curious")
        self.assertEqual(sess2.message_count, 4)

    async def test_paginated_history_and_guest_migration(self):
        sess = await self.use_case.create_session(title="Lịch sử dài")
        for idx in range(1, 6):
            await self.use_case.record_turn(
                session_id=sess.session_id,
                user_text=f"Câu hỏi số {idx}",
                assistant_text=f"Trả lời số {idx}",
            )

        page1 = await self.use_case.get_history(sess.session_id, page=1, limit=4)
        self.assertEqual(page1.total_count, 10)
        self.assertTrue(page1.has_more)
        self.assertEqual(
            [m.content for m in page1.messages],
            ["Câu hỏi số 4", "Trả lời số 4", "Câu hỏi số 5", "Trả lời số 5"],
        )

        page2 = await self.use_case.get_history(sess.session_id, page=2, limit=4)
        self.assertTrue(page2.has_more)
        self.assertEqual(
            [m.content for m in page2.messages],
            ["Câu hỏi số 2", "Trả lời số 2", "Câu hỏi số 3", "Trả lời số 3"],
        )

        page3 = await self.use_case.get_history(sess.session_id, page=3, limit=4)
        self.assertFalse(page3.has_more)
        self.assertEqual(
            [m.content for m in page3.messages],
            ["Câu hỏi số 1", "Trả lời số 1"],
        )

        migrated, saved = await self.use_case.migrate_guest_messages(
            [
                (ChatMessageSender.USER, "Tin nhắn tạm đầu tiên của khách"),
                (ChatMessageSender.ASSISTANT, "Sora chào bạn!"),
            ]
        )
        self.assertEqual(migrated.title, "Tin nhắn tạm đầu tiên của khách")
        self.assertEqual(len(saved), 2)

    async def test_cascade_delete_calls_reset_and_clears_messages(self):
        sess = await self.use_case.create_session(title="Sắp xóa")
        await self.use_case.record_turn(
            session_id=sess.session_id,
            user_text="Chào",
            assistant_text="Chào bạn",
        )

        deleted = await self.use_case.delete_session(sess.session_id)
        self.assertTrue(deleted)
        self.assertEqual(self.reset_calls, [sess.session_id])
        self.assertIsNone(await self.use_case.get_session(sess.session_id))
        with self.assertRaises(LookupError):
            await self.use_case.get_history(sess.session_id)


class TestPostgresChatSessionRepositoryAdapter(unittest.IsolatedAsyncioTestCase):
    async def test_postgres_delete_and_backfill_queries(self):
        executed: list[tuple[str, tuple]] = []

        class FakeConn:
            async def fetch(self, query, *args):
                executed.append((query, args))
                if "FROM langgraph_checkpoints" in query:
                    return [{"thread_id": "default"}, {"thread_id": "thread-abc-1234"}]
                return []

            async def fetchrow(self, query, *args):
                executed.append((query, args))
                if "DELETE FROM chat_sessions" in query:
                    return {"session_id": args[0]}
                return None

            async def fetchval(self, query, *args):
                executed.append((query, args))
                return 0

            async def execute(self, query, *args):
                executed.append((query, args))
                return "INSERT 0 1"

            def transaction(self):
                class _Tx:
                    async def __aenter__(self_inner):
                        return None

                    async def __aexit__(self_inner, *_exc):
                        return False

                return _Tx()

        class FakePool:
            def acquire(self):
                class _Acq:
                    async def __aenter__(self_inner):
                        return FakeConn()

                    async def __aexit__(self_inner, *_exc):
                        return False

                return _Acq()

        fake_db = AsyncMock()
        fake_db.get_pool.return_value = FakePool()
        repo = PostgresChatSessionRepository(db_manager=fake_db)

        count = await repo.backfill_from_checkpoints()
        self.assertEqual(count, 2)
        deleted = await repo.delete_session("default")
        self.assertTrue(deleted)
        sql_log = "\n".join(q for q, _ in executed)
        self.assertIn("FROM langgraph_checkpoints", sql_log)
        self.assertIn("DELETE FROM chat_messages WHERE session_id = $1", sql_log)
        self.assertIn("DELETE FROM chat_sessions", sql_log)


class TestChatSessionsAPIAndSync(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryChatSessionRepository()
        self.reset_threads: list[str] = []

        async def fake_reset(tid: str) -> None:
            self.reset_threads.append(tid)

        self.session_uc = ChatSessionUseCase(
            session_repository=self.repo,
            message_repository=self.repo,
            reset_thread_fn=fake_reset,
        )
        self.mock_agent = AsyncMock(spec=BaseAgentService)

        async def fake_stream(messages, thread_id="default", affection_points=None):
            yield AgentStreamEvent(
                event="emotion_update",
                data={
                    "emotion": "happy",
                    "user_emotion": "happy",
                    "assistant_mood": "happy",
                    "emotion_intensity": 0.88,
                    "affection_delta": 2,
                    "affection_points": 52,
                    "relationship_tier": "warm",
                    "response_style": "friendly",
                },
            )
            yield AgentStreamEvent(
                event="play_animation",
                data={"animation": "POS/Happy.fbx"},
            )
            yield AgentStreamEvent(
                event="text_chunk",
                data={"content": "Chào bạn nhé!"},
            )
            yield AgentStreamEvent(
                event="done",
                data={
                    "thread_id": thread_id,
                    "content": "Chào bạn nhé!",
                    "assistant_mood": "happy",
                    "affection_points": 52,
                    "relationship_tier": "warm",
                },
            )

        self.mock_agent.stream = fake_stream
        self.agent_uc = AgentUseCase(
            agent_service=self.mock_agent,
            chat_session_use_case=self.session_uc,
        )
        app.dependency_overrides[get_chat_session_use_case] = lambda: self.session_uc
        app.dependency_overrides[get_agent_use_case] = lambda: self.agent_uc
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_chat_session_crud_and_stream_persistence(self):
        create_resp = self.client.post("/api/chat/sessions", json={})
        self.assertEqual(create_resp.status_code, 201)
        session = create_resp.json()
        sid = session["session_id"]

        stream_resp = self.client.post(
            "/api/agent/stream",
            json={
                "messages": [{"role": "user", "content": "Hôm nay giúp mình học Docker nhé"}],
                "thread_id": sid,
            },
        )
        self.assertEqual(stream_resp.status_code, 200)
        self.assertIn("event: done", stream_resp.text)

        list_resp = self.client.get("/api/chat/sessions")
        self.assertEqual(list_resp.status_code, 200)
        items = list_resp.json()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "Hôm nay giúp mình học Docker nhé")
        self.assertEqual(items[0]["message_count"], 2)
        self.assertEqual(items[0]["last_mood"], "happy")
        self.assertEqual(items[0]["affection_points"], 52)

        hist_resp = self.client.get(f"/api/chat/sessions/{sid}/messages?page=1&limit=30")
        self.assertEqual(hist_resp.status_code, 200)
        hist = hist_resp.json()
        self.assertEqual(hist["total_count"], 2)
        self.assertEqual(hist["messages"][1]["metadata"]["source"], "text")
        self.assertEqual(hist["messages"][1]["metadata"]["animation"], "POS/Happy.fbx")

        patch_resp = self.client.patch(
            f"/api/chat/sessions/{sid}",
            json={"title": "Docker Lab"},
        )
        self.assertEqual(patch_resp.status_code, 200)
        self.assertEqual(patch_resp.json()["title"], "Docker Lab")

        del_resp = self.client.delete(f"/api/chat/sessions/{sid}")
        self.assertEqual(del_resp.status_code, 200)
        self.assertTrue(del_resp.json()["deleted"])
        self.assertEqual(self.reset_threads, [sid])
        self.assertEqual(
            self.client.get(f"/api/chat/sessions/{sid}/messages").status_code,
            404,
        )

    def test_delete_agent_thread_syncs_session_deletion(self):
        created = self.client.post("/api/chat/sessions", json={"title": "Cần xóa"})
        sid = created.json()["session_id"]

        resp = self.client.delete(f"/api/agent/threads/{sid}")
        self.assertEqual(resp.status_code, 200)
        self.mock_agent.reset_thread.assert_awaited_once_with(sid)
        self.assertEqual(self.client.get("/api/chat/sessions").json(), [])


class TestVoiceSessionPersistenceSync(unittest.IsolatedAsyncioTestCase):
    async def test_voice_turn_persists_once_with_voice_source(self):
        repo = InMemoryChatSessionRepository()
        session_uc = ChatSessionUseCase(session_repository=repo, message_repository=repo)

        class StubAgent(BaseAgentService):
            async def run(self, messages, thread_id="default", affection_points=None):
                raise NotImplementedError

            async def stream(self, messages, thread_id="default", affection_points=None):
                yield AgentStreamEvent(
                    event="emotion_update",
                    data={
                        "emotion": "happy",
                        "user_emotion": "happy",
                        "assistant_mood": "excited",
                        "emotion_intensity": 0.9,
                        "affection_delta": 2,
                        "affection_points": 58,
                        "relationship_tier": "warm",
                    },
                )
                yield AgentStreamEvent(
                    event="play_animation",
                    data={"animation": "POS/Wave.fbx"},
                )
                yield AgentStreamEvent(
                    event="text_chunk",
                    data={"content": "Chào bạn qua voice nhé!"},
                )
                yield AgentStreamEvent(
                    event="done",
                    data={
                        "thread_id": thread_id,
                        "content": "Chào bạn qua voice nhé!",
                        "assistant_mood": "excited",
                        "affection_points": 58,
                        "relationship_tier": "warm",
                    },
                )

            async def reset_thread(self, thread_id: str) -> None:
                return None

        agent_uc = AgentUseCase(agent_service=StubAgent(), chat_session_use_case=session_uc)

        class StubSTT(BaseSTTService):
            async def transcribe(self, pcm_f32_bytes: bytes, sample_rate: int = 16000, language=None):
                return TranscriptionResult(text="Alo Sora ơi", language="vi", is_final=True)

        class StubTTS(BaseTTSService):
            async def synthesize_stream(self, request: TTSSynthesisRequest):
                if False:
                    yield AudioChunk(pcm_s16le=b"", sample_rate=48000, channels=1)

        class StubVAD(BaseVADService):
            def speech_probability(self, pcm_f32_bytes: bytes, sample_rate: int = 16000) -> float:
                return 0.0

        with tempfile.TemporaryDirectory() as tmp:
            pc = RTCPeerConnection()
            try:
                voice_session = VoiceSession(
                    session_id="ws-1",
                    pc=pc,
                    tts_track=PCMStreamAudioTrack(),
                    agent_factory=lambda _p: agent_uc,
                    stt_service=StubSTT(),
                    tts_service=StubTTS(),
                    vad_service=StubVAD(),
                    voice_catalog=FolderVoiceReferenceCatalog(tmp),
                    initial_config=VoiceSessionConfig(
                        thread_id="voice-sess-1",
                        tts_enabled=False,
                        barge_in_enabled=True,
                    ),
                    chat_session_use_case=session_uc,
                )
                await voice_session._run_turn(gen_id=0, audio_pcm_f32=b"\x01\x02\x03\x04" * 800)
            finally:
                await pc.close()

        history = await session_uc.get_history("voice-sess-1", page=1, limit=20)
        self.assertEqual(history.total_count, 2)
        self.assertEqual(history.messages[0].content, "Alo Sora ơi")
        self.assertEqual(history.messages[0].metadata.source, "voice")
        self.assertEqual(history.messages[1].content, "Chào bạn qua voice nhé!")
        self.assertEqual(history.messages[1].metadata.source, "voice")
        self.assertEqual(history.messages[1].metadata.assistant_mood, "excited")
        self.assertEqual(history.messages[1].metadata.animation, "POS/Wave.fbx")


if __name__ == "__main__":
    unittest.main()
