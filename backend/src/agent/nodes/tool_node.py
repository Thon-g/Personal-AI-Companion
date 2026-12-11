import logging
from typing import Any, Sequence

from langchain_core.messages import ToolMessage
from langgraph.prebuilt import ToolNode

from src.agent.state import AgentState
from src.core.interfaces.mcp import BaseToolProvider

logger = logging.getLogger(__name__)


class AgentToolNode:
    """LangGraph node executing MCP/LangChain tools with graceful error recovery."""

    def __init__(
        self,
        tool_provider: BaseToolProvider | None = None,
        tools: Sequence[Any] | None = None,
    ):
        self._tool_provider = tool_provider
        self._explicit_tools = list(tools) if tools is not None else None
        self._cached_signature: tuple[tuple[int, str], ...] | None = None
        self._cached_runner: ToolNode | None = None

    def get_tools(self) -> list[Any]:
        """Return currently active tools from explicit injection or provider."""
        if self._explicit_tools is not None:
            return list(self._explicit_tools)
        if self._tool_provider is not None:
            return self._tool_provider.get_tools()
        return []

    def _get_runner(self, tools: list[Any]) -> ToolNode:
        signature = tuple((id(tool), str(getattr(tool, "name", ""))) for tool in tools)
        if self._cached_runner is None or self._cached_signature != signature:
            self._cached_runner = ToolNode(
                tools,
                handle_tool_errors=self._format_tool_error,
            )
            self._cached_signature = signature
        return self._cached_runner

    @staticmethod
    def _format_tool_error(exc: Exception) -> str:
        logger.warning("Tool execution failed cleanly: %s", exc)
        return f"Tool execution error: {exc}"

    async def __call__(self, state: AgentState) -> dict[str, Any]:
        tools = self.get_tools()
        if not tools:
            return {"messages": []}

        runner = self._get_runner(tools)
        try:
            return await runner.ainvoke(state)
        except Exception as exc:
            logger.exception("Unexpected AgentToolNode failure: %s", exc)
            messages = state.get("messages", [])
            last_msg = messages[-1] if messages else None
            tool_calls = getattr(last_msg, "tool_calls", None) or []
            fallback_messages = [
                ToolMessage(
                    content=f"Tool unavailable: {exc}",
                    name=str(call.get("name", "unknown")),
                    tool_call_id=str(call.get("id", f"fallback_{idx}")),
                    status="error",
                )
                for idx, call in enumerate(tool_calls)
            ]
            return {"messages": fallback_messages}
