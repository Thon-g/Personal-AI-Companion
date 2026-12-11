import sys
import unittest
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from src.agent.graph import LangGraphAgentService
from src.core.interfaces.embeddings import BaseEmbeddingService
from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.llm import BaseLLMService
from src.core.interfaces.memory import BaseKnowledgeRepository, BaseMemoryRepository
from src.domain.models.chat import ChatMessage, ChatRole, LLMResponse
from src.domain.models.memory import (
    KnowledgeChunk,
    KnowledgeSearchResult,
    MemoryEntry,
    MemorySearchResult,
)
from src.domain.models.assistant import (
    EmotionEvaluation,
    EmotionType,
    JudgeContext,
    ResponseStyle,
)


class FakeChatModel(BaseChatModel):
    model: str = "fake-memory-llm"
    reply_text: str = "Minh nho roi!"
    recorded_batches: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "fake-memory-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.recorded_batches.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply_text))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.recorded_batches.append(list(messages))
        text = self.reply_text
        if messages and isinstance(messages[0], SystemMessage) and "Tom tat" in str(messages[0].content):
            text = "Nguoi dung thich matcha va hay tro chuyen buoi toi."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
        self.recorded_batches.append(list(messages))
        chunk = ChatGenerationChunk(message=AIMessageChunk(content=self.reply_text))
        if run_manager is not None:
            await run_manager.on_llm_new_token(self.reply_text, chunk=chunk)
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
    def __init__(self, delta: int = 4, importance: float = 0.85):
        self._delta = delta
        self._importance = importance

    async def evaluate(self, context: JudgeContext) -> EmotionEvaluation:
        return EmotionEvaluation(
            emotion=EmotionType.HAPPY,
            emotion_intensity=0.88,
            affection_delta=self._delta,
            animation="",
            response_style=ResponseStyle.FRIENDLY,
        )

    async def score_importance(self, text: str) -> float:
        return self._importance


class FakeEmbeddingService(BaseEmbeddingService):
    async def embed_text(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 0.5]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [await self.embed_text(t) for t in texts]


class InMemoryVectorMemoryRepo(BaseMemoryRepository):
    def __init__(self) -> None:
        self.entries: list[MemoryEntry] = []

    async def save_memory(self, entry: MemoryEntry, embedding: Sequence[float]) -> MemoryEntry:
        saved = MemoryEntry(
            id=f"mem-{len(self.entries) + 1}",
            thread_id=entry.thread_id,
            content=entry.content,
            importance=entry.importance,
            metadata=entry.metadata,
        )
        self.entries.append(saved)
        return saved

    async def search_memories(
        self,
        query_embedding: Sequence[float],
        thread_id: str | None = None,
        top_k: int = 5,
    ) -> list[MemorySearchResult]:
        matched = [
            entry for entry in self.entries if not thread_id or entry.thread_id == thread_id
        ]
        return [MemorySearchResult(entry=item, score=0.95) for item in matched[:top_k]]

    async def delete_memories_by_thread(self, thread_id: str) -> int:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.thread_id != thread_id]
        return before - len(self.entries)


class InMemoryKnowledgeRepo(BaseKnowledgeRepository):
    def __init__(self, results: list[KnowledgeSearchResult] | None = None) -> None:
        self._results = results or []

    async def save_document(self, document, chunks, embeddings):
        return document

    async def search_chunks(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[KnowledgeSearchResult]:
        return self._results[:top_k]

    async def list_documents(self):
        return []

    async def delete_document(self, document_id: str) -> bool:
        return False


class TestMemoryNodesAndCheckpointer(unittest.IsolatedAsyncioTestCase):
    async def test_memory_recall_injects_context_into_chat_prompt(self):
        repo = InMemoryVectorMemoryRepo()
        await repo.save_memory(
            MemoryEntry(
                thread_id="thread-recall",
                content="Nguoi dung thich uong tra sua matcha it duong",
                importance=0.9,
            ),
            embedding=[1.0, 0.5, 0.2],
        )
        chat_model = FakeChatModel(recorded_batches=[])
        agent = LangGraphAgentService(
            judge_service=FakeJudgeService(),
            llm_service=FakeLLMService(chat_model),
            checkpointer=InMemorySaver(),
            embedding_service=FakeEmbeddingService(),
            memory_repository=repo,
            memory_enabled=True,
            memory_top_k=3,
            summarize_threshold=20,
        )

        response = await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Hom nay uong gi ngon?")],
            thread_id="thread-recall",
            affection_points=50,
        )

        self.assertIn("tra sua matcha", response.metadata["recalled_context"])
        sent_system = chat_model.recorded_batches[0][0]
        self.assertIsInstance(sent_system, SystemMessage)
        self.assertIn("tra sua matcha", str(sent_system.content))

    async def test_checkpointer_persists_history_and_affection_across_turns(self):
        chat_model = FakeChatModel(recorded_batches=[])
        checkpointer = InMemorySaver()
        agent = LangGraphAgentService(
            judge_service=FakeJudgeService(delta=4),
            llm_service=FakeLLMService(chat_model),
            checkpointer=checkpointer,
            memory_enabled=False,
        )

        turn1 = await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Chao Sora")],
            thread_id="thread-persist",
            affection_points=None,
        )
        turn2 = await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Ban dang lam gi do?")],
            thread_id="thread-persist",
            affection_points=None,
        )

        self.assertEqual(turn1.affection_points, 54)
        self.assertEqual(turn2.affection_points, 58)
        second_turn_messages = chat_model.recorded_batches[1]
        self.assertGreaterEqual(len(second_turn_messages), 4)

    async def test_summarize_node_compresses_old_messages_and_saves_memory(self):
        repo = InMemoryVectorMemoryRepo()
        chat_model = FakeChatModel(recorded_batches=[])
        checkpointer = InMemorySaver()
        agent = LangGraphAgentService(
            judge_service=FakeJudgeService(delta=2, importance=0.82),
            llm_service=FakeLLMService(chat_model),
            checkpointer=checkpointer,
            embedding_service=FakeEmbeddingService(),
            memory_repository=repo,
            memory_enabled=True,
            summarize_threshold=4,
            keep_recent_messages=2,
        )

        await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Minh ten la An")],
            thread_id="thread-sum",
        )
        await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Minh thich lap trinh Python")],
            thread_id="thread-sum",
        )

        self.assertEqual(len(repo.entries), 1)
        self.assertEqual(repo.entries[0].thread_id, "thread-sum")
        self.assertAlmostEqual(repo.entries[0].importance, 0.82)

        snapshot = await agent._graph.aget_state({"configurable": {"thread_id": "thread-sum"}})
        self.assertEqual(len(snapshot.values["messages"]), 2)

    async def test_reset_thread_clears_checkpointer_and_memories(self):
        repo = InMemoryVectorMemoryRepo()
        await repo.save_memory(
            MemoryEntry(thread_id="thread-del", content="Ky uc cu", importance=0.5),
            embedding=[1.0, 1.0, 1.0],
        )
        checkpointer = InMemorySaver()
        agent = LangGraphAgentService(
            judge_service=FakeJudgeService(),
            llm_service=FakeLLMService(FakeChatModel(recorded_batches=[])),
            checkpointer=checkpointer,
            embedding_service=FakeEmbeddingService(),
            memory_repository=repo,
            memory_enabled=True,
        )

        await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Luu hoi thoai nay")],
            thread_id="thread-del",
        )
        await agent.reset_thread("thread-del")

        self.assertEqual(len(repo.entries), 0)
        tup = await checkpointer.aget_tuple({"configurable": {"thread_id": "thread-del"}})
        self.assertIsNone(tup)

    async def test_knowledge_recall_injects_cv_chunks_and_normalizes_multipart_ai(self):
        know_repo = InMemoryKnowledgeRepo(
            results=[
                KnowledgeSearchResult(
                    chunk=KnowledgeChunk(
                        id="c1",
                        document_id="d1",
                        chunk_index=0,
                        content="Phan Minh Thong - Backend Intern - Du an E-Multivendor Platform",
                    ),
                    filename="CV.pdf",
                    score=0.72,
                )
            ]
        )
        chat_model = FakeChatModel(recorded_batches=[])
        checkpointer = InMemorySaver()
        agent = LangGraphAgentService(
            judge_service=FakeJudgeService(),
            llm_service=FakeLLMService(chat_model),
            checkpointer=checkpointer,
            embedding_service=FakeEmbeddingService(),
            knowledge_repository=know_repo,
            memory_enabled=True,
            knowledge_top_k=3,
        )

        res = await agent.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Toi co du an nao?")],
            thread_id="thread-rag",
        )

        self.assertIn("E-Multivendor Platform", res.metadata["recalled_context"])
        sent_system = chat_model.recorded_batches[0][0]
        self.assertIn("[Tai lieu kien thuc]", str(sent_system.content))
        self.assertIn("CV.pdf", str(sent_system.content))

        snapshot = await agent._graph.aget_state({"configurable": {"thread_id": "thread-rag"}})
        last_msg = snapshot.values["messages"][-1]
        self.assertIsInstance(last_msg.content, str)

        prepared = agent._chat_node._prepare_messages(
            {
                "messages": [
                    AIMessage(
                        content=[
                            {
                                "type": "text",
                                "text": "Tra loi cu",
                                "extras": {"signature": "sig"},
                            }
                        ]
                    )
                ]
            }
        )
        self.assertEqual(prepared[1].content, "Tra loi cu")


if __name__ == "__main__":
    unittest.main()
