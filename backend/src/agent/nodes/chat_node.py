import logging
from pathlib import Path
from typing import Any, Sequence
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from src.agent.nodes.helpers import (
    collect_tools_used_in_turn,
    count_tool_rounds_in_turn,
    extract_message_text,
    find_latest_human_message,
    message_role_label,
)
from src.agent.state import AgentState
from src.core.interfaces.llm import BaseLLMService
from src.core.interfaces.mcp import BaseToolProvider, BaseToolRouter

logger = logging.getLogger(__name__)

DEFAULT_PERSONA_PATH = Path(__file__).resolve().parent.parent / "prompts" / "persona.txt"
DEFAULT_EXAMPLE_PERSONA_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "persona.example.txt"
)


def _chunk_to_ai_message(merged: Any) -> AIMessage:
    """Convert an accumulated AIMessageChunk or message into a concrete AIMessage."""
    if merged is None:
        return AIMessage(content="")
    if isinstance(merged, AIMessage) and type(merged).__name__ == "AIMessage":
        return merged
    return AIMessage(
        content=getattr(merged, "content", ""),
        tool_calls=list(getattr(merged, "tool_calls", None) or []),
        invalid_tool_calls=list(getattr(merged, "invalid_tool_calls", None) or []),
        additional_kwargs=dict(getattr(merged, "additional_kwargs", None) or {}),
        response_metadata=dict(getattr(merged, "response_metadata", None) or {}),
        usage_metadata=getattr(merged, "usage_metadata", None),
        id=getattr(merged, "id", None),
    )


class ChatNode:
    """LangGraph node generating the assistant reply from persona and judge state."""

    def __init__(
        self,
        llm_service: BaseLLMService,
        prompt_path: Path | None = None,
        tool_provider: BaseToolProvider | None = None,
        tool_router: BaseToolRouter | None = None,
        tools: Sequence[Any] | None = None,
        max_tool_iterations: int = 5,
    ):
        self._llm_service = llm_service
        if prompt_path is not None:
            resolved_path = prompt_path
        elif DEFAULT_PERSONA_PATH.is_file():
            resolved_path = DEFAULT_PERSONA_PATH
        else:
            resolved_path = DEFAULT_EXAMPLE_PERSONA_PATH
        self._persona_template = resolved_path.read_text(encoding="utf-8")
        self._tool_provider = tool_provider
        self._tool_router = tool_router
        self._explicit_tools = list(tools) if tools is not None else None
        self._max_tool_iterations = max(1, int(max_tool_iterations))
        self._turn_tool_cache: dict[tuple[str, int, str], list[str]] = {}

    async def _select_active_tools(
        self,
        state: AgentState,
        all_tools: list[Any],
    ) -> list[Any]:
        if not all_tools or self._tool_router is None:
            return all_tools

        messages = state.get("messages", [])
        human_idx, human_text = find_latest_human_message(messages)
        if not human_text:
            return []

        thread_id = str(state.get("thread_id") or "default")
        cache_key = (thread_id, human_idx, human_text)
        selected_names = self._turn_tool_cache.get(cache_key)
        if selected_names is None:
            recent = [
                {
                    "role": message_role_label(msg).lower(),
                    "content": extract_message_text(msg.content),
                }
                for msg in messages[max(0, human_idx - 4) : human_idx]
            ]
            selected = await self._tool_router.select_tools(
                query=human_text,
                tools=all_tools,
                recent_history=recent,
            )
            selected_names = [
                str(getattr(tool, "name", ""))
                for tool in selected
                if getattr(tool, "name", "")
            ]
            if len(self._turn_tool_cache) >= 64:
                self._turn_tool_cache.pop(next(iter(self._turn_tool_cache)))
            self._turn_tool_cache[cache_key] = selected_names

        allowed_names = set(selected_names)
        allowed_names.update(collect_tools_used_in_turn(messages))
        return [
            tool
            for tool in all_tools
            if str(getattr(tool, "name", "")) in allowed_names
        ]

    def _resolve_tools(self) -> list[Any]:
        if self._explicit_tools is not None:
            return list(self._explicit_tools)
        if self._tool_provider is not None:
            return self._tool_provider.get_tools()
        return []

    def _build_system_prompt(self, state: AgentState, extra_system_notes: list[str]) -> str:
        recalled = state.get("recalled_context", "").strip() or "Chua co ky uc lien quan."
        user_emotion = state.get("user_emotion") or state.get("emotion", "neutral")
        base_prompt = self._persona_template.format(
            relationship_tier=state.get("relationship_tier", "neutral"),
            affection_points=state.get("affection_points", 50),
            affection_delta=state.get("affection_delta", 0),
            positive_streak=state.get("positive_streak", 0),
            negative_streak=state.get("negative_streak", 0),
            assistant_mood=state.get("assistant_mood", "neutral"),
            user_emotion=user_emotion,
            emotion=user_emotion,
            user_attitude=state.get("user_attitude", "neutral"),
            attitude_target=state.get("attitude_target", "unclear"),
            facial_expression=state.get("facial_expression", "neutral"),
            emotion_intensity=state.get("emotion_intensity", 0.5),
            response_style=state.get("response_style", "neutral_polite"),
            recalled_context=recalled,
        )
        if not extra_system_notes:
            return base_prompt
        merged_notes = "\n".join(extra_system_notes)
        return f"{base_prompt}\n\nBo sung ngu canh:\n{merged_notes}"

    def _prepare_messages(self, state: AgentState) -> list[BaseMessage]:
        extra_system_notes: list[str] = []
        conversation: list[BaseMessage] = []
        for msg in state.get("messages", []):
            if isinstance(msg, SystemMessage):
                text = extract_message_text(msg.content).strip()
                if text:
                    extra_system_notes.append(text)
            elif (
                isinstance(msg, AIMessage)
                and not isinstance(msg.content, str)
                and not getattr(msg, "tool_calls", None)
            ):
                conversation.append(
                    AIMessage(
                        content=extract_message_text(msg.content),
                        id=getattr(msg, "id", None),
                    )
                )
            else:
                conversation.append(msg)

        system_prompt = self._build_system_prompt(state, extra_system_notes)
        return [SystemMessage(content=system_prompt), *conversation]

    async def __call__(self, state: AgentState) -> dict[str, Any]:
        lc_messages = self._prepare_messages(state)
        chat_model = self._llm_service.get_chat_model()
        active_tools = await self._select_active_tools(state, self._resolve_tools())
        tool_rounds = count_tool_rounds_in_turn(state.get("messages", []))
        can_use_tools = bool(active_tools) and tool_rounds < self._max_tool_iterations

        runnable_model = (
            chat_model.bind_tools(active_tools)
            if can_use_tools and hasattr(chat_model, "bind_tools")
            else chat_model
        )
        try:
            if hasattr(runnable_model, "astream"):
                merged_chunk: Any = None
                async for chunk in runnable_model.astream(lc_messages):
                    merged_chunk = chunk if merged_chunk is None else merged_chunk + chunk
                response = _chunk_to_ai_message(merged_chunk)
            else:
                response = await runnable_model.ainvoke(lc_messages)
        except Exception as exc:
            logger.error("ChatNode LLM stream error: %s", exc)
            mapped = self._llm_service.build_error("chat", exc)
            raise mapped from exc

        if can_use_tools and getattr(response, "tool_calls", None):
            return {"messages": [response]}

        normalized_text = extract_message_text(response.content)
        normalized_message = AIMessage(
            content=normalized_text,
            id=getattr(response, "id", None),
            usage_metadata=getattr(response, "usage_metadata", None),
            additional_kwargs=dict(getattr(response, "additional_kwargs", None) or {}),
            response_metadata=dict(getattr(response, "response_metadata", None) or {}),
        )
        return {"messages": [normalized_message]}
