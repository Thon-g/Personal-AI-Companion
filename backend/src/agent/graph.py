import logging
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from src.agent.nodes.chat_node import ChatNode
from src.agent.nodes.helpers import (
    collect_tools_used_in_turn,
    count_tool_rounds_in_turn,
    extract_message_text,
)
from src.agent.nodes.judge_node import JudgeNode
from src.agent.nodes.memory_node import MemoryRecallNode
from src.agent.nodes.summarize_node import SummarizeNode
from src.agent.nodes.tool_node import AgentToolNode
from src.agent.state import AgentState
from src.core.interfaces.agent import BaseAgentService
from src.core.interfaces.animation import BaseAnimationCatalog
from src.core.interfaces.embeddings import BaseEmbeddingService
from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.llm import BaseLLMService
from src.core.interfaces.mcp import BaseToolProvider, BaseToolRouter
from src.core.interfaces.memory import BaseKnowledgeRepository, BaseMemoryRepository
from src.core.services.emotion_policy import EmotionPolicy
from src.domain.models.chat import ChatMessage, ChatRole
from src.domain.models.assistant import (
    AffectionPolicyConfig,
    AgentResponse,
    AgentStreamEvent,
    AttitudeTarget,
    EmotionEvaluation,
    EmotionType,
    RelationshipTier,
    ResponseStyle,
    UserAttitude,
)

logger = logging.getLogger(__name__)

_ROLE_TO_LC: dict[ChatRole, type[BaseMessage]] = {
    ChatRole.SYSTEM: SystemMessage,
    ChatRole.USER: HumanMessage,
    ChatRole.ASSISTANT: AIMessage,
}


class LangGraphAgentService(BaseAgentService):
    """LangGraph StateGraph connecting memory recall, Laya judge, LLM chat, and summarization."""

    def __init__(
        self,
        judge_service: BaseJudgeService,
        llm_service: BaseLLMService,
        animation_catalog: BaseAnimationCatalog | None = None,
        emotion_policy: EmotionPolicy | None = None,
        checkpointer: Any | None = None,
        embedding_service: BaseEmbeddingService | None = None,
        memory_repository: BaseMemoryRepository | None = None,
        knowledge_repository: BaseKnowledgeRepository | None = None,
        memory_enabled: bool = False,
        memory_top_k: int = 5,
        knowledge_top_k: int = 5,
        summarize_threshold: int = 12,
        keep_recent_messages: int = 4,
        tool_provider: BaseToolProvider | None = None,
        tool_router: BaseToolRouter | None = None,
        tools: Sequence[Any] | None = None,
        max_tool_iterations: int = 5,
        provider_name: str = "",
        model_name: str = "",
        prompt_path: Path | None = None,
        affection_config: AffectionPolicyConfig | None = None,
    ):
        self._judge_service = judge_service
        self._llm_service = llm_service
        self._checkpointer = checkpointer
        self._memory_repository = memory_repository
        self._provider_name = provider_name
        self._model_name = model_name
        self._max_tool_iterations = max(1, int(max_tool_iterations))
        self._emotion_policy = emotion_policy or EmotionPolicy(
            affection_config=affection_config
        )
        self._affection_config = self._emotion_policy.affection_config

        self._memory_node = MemoryRecallNode(
            embedding_service=embedding_service,
            memory_repository=memory_repository,
            knowledge_repository=knowledge_repository,
            top_k=memory_top_k,
            knowledge_top_k=knowledge_top_k,
            enabled=memory_enabled,
        )
        self._judge_node = JudgeNode(
            judge_service=judge_service,
            animation_catalog=animation_catalog,
            emotion_policy=self._emotion_policy,
        )
        self._chat_node = ChatNode(
            llm_service=llm_service,
            prompt_path=prompt_path,
            tool_provider=tool_provider,
            tool_router=tool_router,
            tools=tools,
            max_tool_iterations=self._max_tool_iterations,
        )
        self._tool_node = AgentToolNode(tool_provider=tool_provider, tools=tools)
        self._summarize_node = SummarizeNode(
            llm_service=llm_service,
            embedding_service=embedding_service,
            memory_repository=memory_repository,
            judge_service=judge_service,
            message_threshold=summarize_threshold,
            keep_recent_messages=keep_recent_messages,
            enabled=memory_enabled,
        )
        self._graph = self._build_graph()

    def _route_after_chat(self, state: AgentState) -> str:
        messages = state.get("messages", [])
        if messages and self._tool_node.get_tools():
            last_msg = messages[-1]
            if (
                bool(getattr(last_msg, "tool_calls", None))
                and count_tool_rounds_in_turn(messages) <= self._max_tool_iterations
            ):
                return "tools"
        return "summarize" if self._summarize_node.should_summarize(state) else "end"

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("memory_recall", self._memory_node)
        builder.add_node("judge", self._judge_node)
        builder.add_node("chat", self._chat_node)
        builder.add_node("tools", self._tool_node)
        builder.add_node("summarize", self._summarize_node)

        builder.add_edge(START, "memory_recall")
        builder.add_edge("memory_recall", "judge")
        builder.add_edge("judge", "chat")
        builder.add_conditional_edges(
            "chat",
            self._route_after_chat,
            {"tools": "tools", "summarize": "summarize", "end": END},
        )
        builder.add_edge("tools", "chat")
        builder.add_edge("summarize", END)
        return builder.compile(checkpointer=self._checkpointer)

    async def _resolve_persistent_state(
        self,
        run_config: RunnableConfig,
        affection_points: int | None,
    ) -> tuple[int, EmotionType, int, int, int]:
        resolved_points = (
            self._affection_config.clamp_points(affection_points)
            if affection_points is not None
            else self._affection_config.clamp_points(
                self._affection_config.initial_points
            )
        )
        resolved_mood = EmotionType.NEUTRAL
        resolved_cooldown = 0
        resolved_pos_streak = 0
        resolved_neg_streak = 0

        if self._checkpointer is not None:
            snapshot = await self._graph.aget_state(run_config)
            if snapshot and snapshot.values:
                values = snapshot.values
                if affection_points is None and "affection_points" in values:
                    resolved_points = self._affection_config.clamp_points(
                        values["affection_points"]
                    )
                if "assistant_mood" in values:
                    try:
                        resolved_mood = EmotionType(str(values["assistant_mood"]))
                    except ValueError:
                        resolved_mood = EmotionType.NEUTRAL
                if "animation_cooldown_remaining" in values:
                    resolved_cooldown = max(0, int(values["animation_cooldown_remaining"]))
                if "positive_streak" in values:
                    resolved_pos_streak = max(0, int(values["positive_streak"]))
                if "negative_streak" in values:
                    resolved_neg_streak = max(0, int(values["negative_streak"]))

        return (
            resolved_points,
            resolved_mood,
            resolved_cooldown,
            resolved_pos_streak,
            resolved_neg_streak,
        )

    async def _prepare_invocation(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str,
        affection_points: int | None,
    ) -> tuple[AgentState, RunnableConfig]:
        run_config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": max(25, self._max_tool_iterations * 3 + 10),
        }
        (
            resolved_points,
            resolved_mood,
            resolved_cooldown,
            resolved_pos_streak,
            resolved_neg_streak,
        ) = await self._resolve_persistent_state(run_config, affection_points)
        lc_messages = [
            _ROLE_TO_LC.get(msg.role, HumanMessage)(content=msg.content)
            for msg in messages
        ]
        initial_state: AgentState = {
            "messages": lc_messages,
            "thread_id": thread_id,
            "emotion": EmotionType.NEUTRAL.value,
            "user_emotion": EmotionType.NEUTRAL.value,
            "user_attitude": UserAttitude.NEUTRAL.value,
            "attitude_target": AttitudeTarget.UNCLEAR.value,
            "attitude_intent": "chat",
            "attitude_confidence": 0.0,
            "assistant_mood": resolved_mood.value,
            "emotion_intensity": 0.5,
            "affection_delta": 0,
            "affection_points": resolved_points,
            "positive_streak": resolved_pos_streak,
            "negative_streak": resolved_neg_streak,
            "relationship_tier": self._affection_config.tier_for(resolved_points).value,
            "animation": "",
            "facial_expression": EmotionType.NEUTRAL.value,
            "animation_cooldown_remaining": resolved_cooldown,
            "response_style": ResponseStyle.NEUTRAL_POLITE.value,
            "recalled_context": "",
            "judge_probabilities": {},
        }
        return initial_state, run_config

    def _resolve_model_info(self) -> tuple[str, str]:
        chat_model = self._llm_service.get_chat_model()
        model = (
            self._model_name
            or getattr(chat_model, "model", None)
            or getattr(chat_model, "model_name", None)
            or "unknown"
        )
        provider = self._provider_name or type(self._llm_service).__name__
        return str(provider), str(model)

    def _build_evaluation_from_state(self, state: dict[str, Any]) -> EmotionEvaluation:
        try:
            attitude = UserAttitude(str(state.get("user_attitude", UserAttitude.NEUTRAL.value)))
        except ValueError:
            attitude = UserAttitude.NEUTRAL
        try:
            target = AttitudeTarget(str(state.get("attitude_target", AttitudeTarget.UNCLEAR.value)))
        except ValueError:
            target = AttitudeTarget.UNCLEAR

        return EmotionEvaluation(
            emotion=EmotionType(state["emotion"]),
            emotion_intensity=float(state["emotion_intensity"]),
            user_attitude=attitude,
            attitude_target=target,
            intent=str(state.get("attitude_intent", "chat")),
            attitude_confidence=float(state.get("attitude_confidence", 0.0)),
            affection_delta=int(state["affection_delta"]),
            animation=str(state["animation"]),
            facial_expression=str(state.get("facial_expression", "")),
            response_style=ResponseStyle(state["response_style"]),
            assistant_mood=EmotionType(state.get("assistant_mood", EmotionType.NEUTRAL.value)),
            positive_streak=max(0, int(state.get("positive_streak", 0))),
            negative_streak=max(0, int(state.get("negative_streak", 0))),
            probabilities=dict(state.get("judge_probabilities", {})),
        )

    async def run(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str = "default",
        affection_points: int | None = None,
    ) -> AgentResponse:
        initial_state, run_config = await self._prepare_invocation(
            messages, thread_id, affection_points
        )
        final_state = await self._graph.ainvoke(initial_state, config=run_config)

        reply_message = final_state["messages"][-1]
        content = extract_message_text(reply_message.content)
        evaluation = self._build_evaluation_from_state(final_state)
        provider, model = self._resolve_model_info()
        updated_points = self._affection_config.clamp_points(
            final_state["affection_points"]
        )
        updated_tier = RelationshipTier(final_state["relationship_tier"])

        metadata: dict[str, Any] = {}
        usage = getattr(reply_message, "usage_metadata", None)
        if usage is not None:
            metadata["usage"] = usage
        if final_state.get("recalled_context"):
            metadata["recalled_context"] = final_state["recalled_context"]
        tools_used = collect_tools_used_in_turn(final_state.get("messages", []))
        if tools_used:
            metadata["tools_used"] = tools_used

        return AgentResponse(
            content=content,
            model=model,
            provider=provider,
            thread_id=thread_id,
            emotion_evaluation=evaluation,
            assistant_mood=evaluation.assistant_mood,
            affection_points=updated_points,
            relationship_tier=updated_tier,
            metadata=metadata,
        )

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        thread_id: str = "default",
        affection_points: int | None = None,
    ) -> AsyncIterator[AgentStreamEvent]:
        initial_state, run_config = await self._prepare_invocation(
            messages, thread_id, affection_points
        )
        full_chunks: list[str] = []
        tools_used: list[str] = []
        latest_state: dict[str, Any] = dict(initial_state)
        deferred_emotion_events: list[AgentStreamEvent] = []
        emotions_emitted = False

        try:
            async for mode, payload in self._graph.astream(
                initial_state,
                config=run_config,
                stream_mode=["updates", "messages"],
            ):
                if mode == "updates" and isinstance(payload, dict):
                    if "judge" in payload:
                        judge_out = payload["judge"]
                        latest_state.update(judge_out)
                        deferred_emotion_events = [
                            AgentStreamEvent(
                                event="emotion_update",
                                data={
                                    "emotion": judge_out["emotion"],
                                    "user_emotion": judge_out["user_emotion"],
                                    "user_attitude": judge_out.get("user_attitude", "neutral"),
                                    "attitude_target": judge_out.get("attitude_target", "unclear"),
                                    "intent": judge_out.get("attitude_intent", "chat"),
                                    "attitude_confidence": judge_out.get("attitude_confidence", 0.0),
                                    "assistant_mood": judge_out["assistant_mood"],
                                    "facial_expression": judge_out.get("facial_expression", "neutral"),
                                    "emotion_intensity": judge_out["emotion_intensity"],
                                    "affection_delta": judge_out["affection_delta"],
                                    "affection_points": judge_out["affection_points"],
                                    "positive_streak": judge_out.get("positive_streak", 0),
                                    "negative_streak": judge_out.get("negative_streak", 0),
                                    "relationship_tier": judge_out["relationship_tier"],
                                    "response_style": judge_out["response_style"],
                                    "animation_cooldown_remaining": judge_out[
                                        "animation_cooldown_remaining"
                                    ],
                                },
                            ),
                            AgentStreamEvent(
                                event="play_animation",
                                data={"animation": judge_out["animation"]},
                            ),
                        ]
                    elif "chat" in payload:
                        chat_out = payload["chat"]
                        chat_msgs = chat_out.get("messages") or []
                        if chat_msgs:
                            last_chat_msg = chat_msgs[-1]
                            tool_calls = getattr(last_chat_msg, "tool_calls", None) or []
                            if tool_calls:
                                call_items = []
                                for tc in tool_calls:
                                    name = (
                                        tc.get("name", "")
                                        if isinstance(tc, dict)
                                        else getattr(tc, "name", "")
                                    )
                                    args = (
                                        tc.get("args", {})
                                        if isinstance(tc, dict)
                                        else getattr(tc, "args", {})
                                    )
                                    if name and name not in tools_used:
                                        tools_used.append(str(name))
                                    call_items.append({"name": name, "args": args})
                                yield AgentStreamEvent(
                                    event="tool_call",
                                    data={"tools": call_items},
                                )
                            elif not full_chunks:
                                fallback_text = extract_message_text(last_chat_msg.content)
                                if fallback_text:
                                    if not emotions_emitted:
                                        for deferred_evt in deferred_emotion_events:
                                            yield deferred_evt
                                        emotions_emitted = True
                                    full_chunks.append(fallback_text)
                                    yield AgentStreamEvent(
                                        event="text_chunk",
                                        data={"content": fallback_text},
                                    )
                    elif "tools" in payload:
                        tool_msgs = payload["tools"].get("messages") or []
                        for tool_msg in tool_msgs:
                            yield AgentStreamEvent(
                                event="tool_result",
                                data={
                                    "name": str(getattr(tool_msg, "name", "") or ""),
                                    "status": str(getattr(tool_msg, "status", "success") or "success"),
                                    "content": extract_message_text(
                                        getattr(tool_msg, "content", "")
                                    )[:300],
                                },
                            )
                elif mode == "messages" and isinstance(payload, tuple) and len(payload) == 2:
                    msg_chunk, metadata = payload
                    if isinstance(metadata, dict) and metadata.get("langgraph_node") == "chat":
                        has_tool_call = bool(
                            getattr(msg_chunk, "tool_call_chunks", None)
                            or getattr(msg_chunk, "tool_calls", None)
                        )
                        text = extract_message_text(getattr(msg_chunk, "content", ""))
                        if text and not has_tool_call:
                            if not emotions_emitted:
                                for deferred_evt in deferred_emotion_events:
                                    yield deferred_evt
                                emotions_emitted = True
                            full_chunks.append(text)
                            yield AgentStreamEvent(
                                event="text_chunk",
                                data={"content": text},
                            )
        except Exception as exc:
            logger.exception("Agent stream failed for thread_id=%s", thread_id)
            yield AgentStreamEvent(event="error", data={"message": str(exc)})
            return

        if not emotions_emitted:
            for deferred_evt in deferred_emotion_events:
                yield deferred_evt
            emotions_emitted = True

        done_data: dict[str, Any] = {
            "thread_id": thread_id,
            "content": "".join(full_chunks),
            "assistant_mood": latest_state["assistant_mood"],
            "affection_points": latest_state["affection_points"],
            "relationship_tier": latest_state["relationship_tier"],
        }
        if tools_used:
            done_data["tools_used"] = tools_used

        yield AgentStreamEvent(
            event="done",
            data=done_data,
        )

    async def reset_thread(self, thread_id: str) -> None:
        if self._checkpointer is not None and hasattr(self._checkpointer, "adelete_thread"):
            await self._checkpointer.adelete_thread(thread_id)
        if self._memory_repository is not None:
            await self._memory_repository.delete_memories_by_thread(thread_id)
