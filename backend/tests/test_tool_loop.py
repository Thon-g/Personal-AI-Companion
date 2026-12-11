import sys
import unittest
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from src.agent.graph import LangGraphAgentService
from src.agent.nodes.chat_node import ChatNode
from src.agent.nodes.helpers import message_role_label
from src.agent.nodes.summarize_node import SummarizeNode
from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.llm import BaseLLMService
from src.core.interfaces.mcp import BaseToolRouter
from src.domain.models.assistant import (
    EmotionEvaluation,
    EmotionType,
    JudgeContext,
    ResponseStyle,
)
from src.domain.models.chat import ChatMessage, ChatRole, LLMResponse


@tool
def multiply_numbers(a: int, b: int) -> str:
    """Multiply two integers."""
    return f"Product is {a * b}"


@tool
def failing_tool(query: str) -> str:
    """Tool that intentionally raises an error."""
    raise RuntimeError(f"backend failure for {query}")


class BoundRunnableWrapper:
    def __init__(self, parent: "ScriptedToolChatModel", tools: list[Any]):
        self._parent = parent
        self._tools = list(tools)

    async def ainvoke(self, messages: list[BaseMessage], **_kwargs: Any) -> AIMessage:
        self._parent.bind_calls.append([getattr(t, "name", "") for t in self._tools])
        return await self._parent._next_response(messages, with_tools=True)


class ScriptedToolChatModel(BaseChatModel):
    model: str = "fake-tool-llm"
    scripted_responses: list[AIMessage] = []
    recorded_messages: list[list[BaseMessage]] = []
    bind_calls: list[list[str]] = []
    unbound_calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-chat-model"

    def bind_tools(self, tools: Any, **_kwargs: Any) -> BoundRunnableWrapper:
        return BoundRunnableWrapper(self, list(tools))

    async def _next_response(
        self, messages: list[BaseMessage], with_tools: bool
    ) -> AIMessage:
        self.recorded_messages.append(list(messages))
        if not with_tools:
            self.unbound_calls += 1
        if self.scripted_responses:
            return self.scripted_responses.pop(0)
        return AIMessage(content="Final fallback answer.")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="sync"))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = await self._next_response(messages, with_tools=False)
        return ChatResult(generations=[ChatGeneration(message=reply)])


class FakeLLMService(BaseLLMService):
    def __init__(self, chat_model: BaseChatModel):
        self._chat_model = chat_model

    async def generate(self, messages) -> LLMResponse:
        return LLMResponse(content="unused", model="fake", provider="fake")

    async def stream(self, messages) -> AsyncIterator[str]:
        yield "unused"

    def get_chat_model(self) -> BaseChatModel:
        return self._chat_model


class StaticJudgeService(BaseJudgeService):
    async def evaluate(self, context: JudgeContext) -> EmotionEvaluation:
        return EmotionEvaluation(
            emotion=EmotionType.NEUTRAL,
            emotion_intensity=0.75,
            affection_delta=1,
            animation="NEU/Idle.fbx",
            response_style=ResponseStyle.NEUTRAL_POLITE,
            is_informational=True,
        )


class StaticAnimationCatalog(BaseAnimationCatalog):
    def list_animations(self) -> list[str]:
        return ["NEU/Idle.fbx", "POS/Happy.fbx"]


class SelectiveToolRouter(BaseToolRouter):
    def __init__(self, selected_names: list[str]):
        self._selected_names = selected_names
        self.queries: list[str] = []

    async def select_tools(self, query: str, tools, recent_history=None):
        self.queries.append(query)
        allowed = set(self._selected_names)
        return [t for t in tools if getattr(t, "name", "") in allowed]


class TestAgentToolLoop(unittest.IsolatedAsyncioTestCase):
    async def test_graph_runs_chat_tools_chat_and_preserves_signatures(self):
        first_call = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "multiply_numbers",
                    "args": {"a": 6, "b": 7},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
            additional_kwargs={
                "__gemini_function_call_thought_signatures__": {"call_1": "sig_xyz"}
            },
        )
        second_reply = AIMessage(content="Ket qua cua 6 nhan 7 la 42.")
        chat_model = ScriptedToolChatModel(scripted_responses=[first_call, second_reply])

        service = LangGraphAgentService(
            judge_service=StaticJudgeService(),
            llm_service=FakeLLMService(chat_model),
            animation_catalog=StaticAnimationCatalog(),
            tools=[multiply_numbers],
            max_tool_iterations=3,
            provider_name="gemini",
            model_name="gemini-2.5-flash",
        )

        response = await service.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Tinh 6 * 7 giup minh")],
            thread_id="tool-loop-1",
            affection_points=50,
        )

        self.assertEqual(response.content, "Ket qua cua 6 nhan 7 la 42.")
        self.assertEqual(response.metadata["tools_used"], ["multiply_numbers"])
        self.assertEqual(len(chat_model.bind_calls), 2)

        second_turn_messages = chat_model.recorded_messages[1]
        ai_calls = [m for m in second_turn_messages if isinstance(m, AIMessage)]
        tool_msgs = [m for m in second_turn_messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(ai_calls), 1)
        self.assertEqual(
            ai_calls[0].additional_kwargs["__gemini_function_call_thought_signatures__"][
                "call_1"
            ],
            "sig_xyz",
        )
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("42", str(tool_msgs[0].content))

    async def test_tool_router_skips_tools_on_casual_chat_and_caches_per_turn(self):
        chat_model = ScriptedToolChatModel(
            scripted_responses=[AIMessage(content="Chao ban nha!")]
        )
        router = SelectiveToolRouter(selected_names=[])
        service = LangGraphAgentService(
            judge_service=StaticJudgeService(),
            llm_service=FakeLLMService(chat_model),
            animation_catalog=StaticAnimationCatalog(),
            tools=[multiply_numbers],
            tool_router=router,
            provider_name="gemini",
            model_name="gemini-2.5-flash",
        )

        response = await service.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Chao Sora")],
            thread_id="casual-1",
        )

        self.assertEqual(response.content, "Chao ban nha!")
        self.assertEqual(chat_model.bind_calls, [])
        self.assertEqual(chat_model.unbound_calls, 1)
        self.assertEqual(router.queries, ["Chao Sora"])

    async def test_max_tool_iterations_prevents_infinite_loop(self):
        looping_call_1 = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "multiply_numbers",
                    "args": {"a": 2, "b": 3},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        )
        looping_call_2 = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "multiply_numbers",
                    "args": {"a": 4, "b": 5},
                    "id": "call_2",
                    "type": "tool_call",
                }
            ],
        )
        final_answer = AIMessage(content="Da tinh xong toi da so luot cho phep.")
        chat_model = ScriptedToolChatModel(
            scripted_responses=[looping_call_1, looping_call_2, final_answer]
        )

        service = LangGraphAgentService(
            judge_service=StaticJudgeService(),
            llm_service=FakeLLMService(chat_model),
            animation_catalog=StaticAnimationCatalog(),
            tools=[multiply_numbers],
            max_tool_iterations=2,
            provider_name="gemini",
            model_name="gemini-2.5-flash",
        )

        response = await service.run(
            messages=[ChatMessage(role=ChatRole.USER, content="Tinh nhieu buoc")],
            thread_id="cap-1",
        )

        self.assertEqual(response.content, "Da tinh xong toi da so luot cho phep.")
        self.assertEqual(len(chat_model.bind_calls), 2)
        self.assertEqual(chat_model.unbound_calls, 1)

    async def test_tool_error_recovers_cleanly_and_stream_emits_tool_events(self):
        err_call = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "failing_tool",
                    "args": {"query": "oops"},
                    "id": "call_err",
                    "type": "tool_call",
                }
            ],
        )
        recovery_reply = AIMessage(content="Xin loi, cong cu gap loi tam thoi.")
        chat_model = ScriptedToolChatModel(scripted_responses=[err_call, recovery_reply])

        service = LangGraphAgentService(
            judge_service=StaticJudgeService(),
            llm_service=FakeLLMService(chat_model),
            animation_catalog=StaticAnimationCatalog(),
            tools=[failing_tool],
            provider_name="gemini",
            model_name="gemini-2.5-flash",
        )

        events = []
        async for ev in service.stream(
            messages=[ChatMessage(role=ChatRole.USER, content="Thu goi tool loi")],
            thread_id="stream-err-1",
        ):
            events.append(ev)

        event_names = [ev.event for ev in events]
        self.assertIn("tool_call", event_names)
        self.assertIn("tool_result", event_names)
        self.assertIn("text_chunk", event_names)
        self.assertLess(event_names.index("tool_call"), event_names.index("emotion_update"))
        self.assertLess(event_names.index("tool_result"), event_names.index("emotion_update"))
        self.assertLess(event_names.index("emotion_update"), event_names.index("text_chunk"))
        self.assertLess(event_names.index("play_animation"), event_names.index("text_chunk"))
        self.assertEqual(event_names[-1], "done")
        done_event = events[-1]
        self.assertEqual(done_event.data["tools_used"], ["failing_tool"])
        self.assertIn("xin loi", done_event.data["content"].lower())

        tool_res_event = next(ev for ev in events if ev.event == "tool_result")
        self.assertEqual(tool_res_event.data["status"], "error")
        self.assertIn("backend failure for oops", tool_res_event.data["content"])

    async def test_summarize_node_never_orphans_tool_messages(self):
        fake_llm = FakeLLMService(
            ScriptedToolChatModel(scripted_responses=[AIMessage(content="Tom tat ngan.")])
        )
        mock_embed = AsyncMock()
        mock_embed.embed_text.return_value = [0.1, 0.2]
        mock_mem_repo = AsyncMock()

        node = SummarizeNode(
            llm_service=fake_llm,
            embedding_service=mock_embed,
            memory_repository=mock_mem_repo,
            message_threshold=4,
            keep_recent_messages=2,
            enabled=True,
        )

        m1 = HumanMessage(content="H1", id="m1")
        m2 = AIMessage(content="A1", id="m2")
        m3 = HumanMessage(content="H2", id="m3")
        m4 = AIMessage(
            content="",
            id="m4",
            tool_calls=[{"name": "multiply_numbers", "args": {"a": 1, "b": 2}, "id": "c1"}],
        )
        m5 = ToolMessage(content="Product is 2", tool_call_id="c1", name="multiply_numbers", id="m5")
        m6 = AIMessage(content="Ket qua 2", id="m6")

        self.assertEqual(message_role_label(m5), "Tool")

        result = await node({"messages": [m1, m2, m3, m4, m5, m6], "thread_id": "t1"})
        removed_ids = [rm.id for rm in result.get("messages", [])]
        self.assertIn("m1", removed_ids)
        self.assertIn("m2", removed_ids)
        self.assertIn("m3", removed_ids)
        self.assertNotIn("m4", removed_ids)
        self.assertNotIn("m5", removed_ids)

    async def test_chat_node_streams_chunks_and_preserves_signatures(self):
        class StreamingBoundModel:
            def __init__(self):
                self.astream_called = False

            def bind_tools(self, _tools: Any, **_kwargs: Any):
                return self

            async def astream(self, _messages: list[BaseMessage]):
                self.astream_called = True
                yield AIMessageChunk(
                    content="Dang tra ",
                    tool_call_chunks=[{"name": "multiply_numbers", "args": "{\"a\":", "id": "sig_1", "index": 0}],
                    additional_kwargs={"__gemini_function_call_thought_signatures__": {"sig_1": "enc_sig"}},
                )
                yield AIMessageChunk(
                    content="cuu",
                    tool_call_chunks=[{"name": None, "args": " 3, \"b\": 4}", "id": None, "index": 0}],
                )

        stream_model = StreamingBoundModel()
        node = ChatNode(
            llm_service=FakeLLMService(stream_model),  # type: ignore[arg-type]
            tools=[multiply_numbers],
        )
        out = await node({"messages": [HumanMessage(content="3 nhan 4?")], "thread_id": "s1"})
        self.assertTrue(stream_model.astream_called)
        msg = out["messages"][0]
        self.assertIsInstance(msg, AIMessage)
        self.assertEqual(msg.tool_calls[0]["name"], "multiply_numbers")
        self.assertEqual(msg.tool_calls[0]["args"], {"a": 3, "b": 4})
        self.assertEqual(
            msg.additional_kwargs["__gemini_function_call_thought_signatures__"]["sig_1"],
            "enc_sig",
        )


if __name__ == "__main__":
    unittest.main()
