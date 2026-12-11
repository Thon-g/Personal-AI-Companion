from contextlib import AsyncExitStack
import json
import logging
from typing import Any, Awaitable, Callable, Sequence

from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest, MCPToolCallResult
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult

from src.core.interfaces.mcp import BaseToolProvider
from src.domain.models.mcp import MCPServerStatus, MCPToolInfo, MCPToolsOverview

logger = logging.getLogger(__name__)


def parse_tool_name_set(raw_names: str | Sequence[str] | None) -> set[str]:
    """Parse comma-separated string or sequence into normalized tool names."""
    if not raw_names:
        return set()
    if isinstance(raw_names, str):
        return {item.strip() for item in raw_names.split(",") if item.strip()}
    return {str(item).strip() for item in raw_names if str(item).strip()}


class OutputLimitToolInterceptor:
    """MCP interceptor truncating oversized tool results to protect LLM context."""

    def __init__(self, max_chars: int = 4000):
        self._max_chars = max(200, int(max_chars))

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        result = await handler(request)
        return self._truncate_result(result)

    def _truncate_result(self, result: MCPToolCallResult) -> MCPToolCallResult:
        suffix = "\n...[truncated]"
        if isinstance(result, ToolMessage) and isinstance(result.content, str):
            if len(result.content) <= self._max_chars:
                return result
            return result.model_copy(
                update={"content": result.content[: self._max_chars] + suffix}
            )

        if isinstance(result, CallToolResult) and result.content:
            remaining = self._max_chars
            updated_blocks = []
            changed = False
            for block in result.content:
                if getattr(block, "type", None) == "text" and hasattr(block, "text"):
                    text = str(block.text)
                    if len(text) > remaining:
                        clipped = text[: max(0, remaining)] + suffix
                        updated_blocks.append(
                            block.model_copy(update={"text": clipped})
                            if hasattr(block, "model_copy")
                            else block
                        )
                        remaining = 0
                        changed = True
                        continue
                    remaining = max(0, remaining - len(text))
                updated_blocks.append(block)
            if changed:
                return result.model_copy(update={"content": updated_blocks})

        return result


def parse_mcp_servers_config(servers_json: str) -> dict[str, dict[str, Any]]:
    """Parse external MCP servers JSON object into connection definitions."""
    raw = (servers_json or "").strip()
    if not raw or raw == "{}":
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid MCP_SERVERS_JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("MCP_SERVERS_JSON must decode to a JSON object keyed by server name")
    validated: dict[str, dict[str, Any]] = {}
    for name, config in parsed.items():
        if not isinstance(name, str) or not isinstance(config, dict):
            raise ValueError(f"Invalid MCP server config entry for key {name!r}")
        validated[name] = config
    return validated


class MCPToolManager(BaseToolProvider):
    """Lifecycle manager connecting built-in FastMCP and external MCP servers."""

    def __init__(
        self,
        enabled: bool = True,
        builtin_enabled: bool = True,
        builtin_server_factory: Callable[[], Any] | None = None,
        servers_json: str = "{}",
        tool_name_prefix: bool = False,
        handle_tool_errors: bool = True,
        allowed_tools: str | Sequence[str] | None = None,
        blocked_tools: str | Sequence[str] | None = None,
        max_result_chars: int = 4000,
    ):
        self._enabled = enabled
        self._builtin_enabled = builtin_enabled
        self._builtin_server_factory = builtin_server_factory
        self._servers_json = servers_json
        self._tool_name_prefix = tool_name_prefix
        self._handle_tool_errors = handle_tool_errors
        self._allowed_tools = parse_tool_name_set(allowed_tools)
        self._blocked_tools = parse_tool_name_set(blocked_tools)
        self._interceptors = [OutputLimitToolInterceptor(max_chars=max_result_chars)]

        self._exit_stack: AsyncExitStack | None = None
        self._tools: list[Any] = []
        self._tool_infos: list[MCPToolInfo] = []
        self._server_statuses: list[MCPServerStatus] = []
        self._initialized = False

    async def setup(self) -> None:
        if self._initialized:
            return

        self._tools = []
        self._tool_infos = []
        self._server_statuses = []
        self._exit_stack = AsyncExitStack()

        if not self._enabled:
            self._initialized = True
            return

        if self._builtin_enabled and self._builtin_server_factory is not None:
            await self._setup_builtin_server()

        await self._setup_external_servers()
        self._initialized = True

    async def _setup_builtin_server(self) -> None:
        assert self._exit_stack is not None
        assert self._builtin_server_factory is not None
        try:
            server = self._builtin_server_factory()
            session = await self._exit_stack.enter_async_context(
                create_connected_server_and_client_session(server)
            )
            loaded_tools = await load_mcp_tools(
                session,
                server_name="builtin",
                tool_interceptors=self._interceptors,
                tool_name_prefix=self._tool_name_prefix,
                handle_tool_errors=self._handle_tool_errors,
            )
            added = self._register_tools(loaded_tools, server_name="builtin")
            self._server_statuses.append(
                MCPServerStatus(
                    name="builtin",
                    transport="memory",
                    connected=True,
                    tool_count=added,
                )
            )
        except Exception as exc:
            logger.warning("Built-in MCP server failed to initialize: %s", exc)
            self._server_statuses.append(
                MCPServerStatus(
                    name="builtin",
                    transport="memory",
                    connected=False,
                    tool_count=0,
                    error=str(exc),
                )
            )

    async def _setup_external_servers(self) -> None:
        try:
            connections = parse_mcp_servers_config(self._servers_json)
        except ValueError as exc:
            logger.warning("Skipping external MCP servers: %s", exc)
            self._server_statuses.append(
                MCPServerStatus(
                    name="external_config",
                    transport="config",
                    connected=False,
                    tool_count=0,
                    error=str(exc),
                )
            )
            return

        for server_name, config in connections.items():
            transport = str(config.get("transport", "unknown"))
            try:
                client = MultiServerMCPClient(
                    connections={server_name: config},  # type: ignore[arg-type]
                    tool_interceptors=self._interceptors,
                    tool_name_prefix=self._tool_name_prefix,
                    handle_tool_errors=self._handle_tool_errors,
                )
                loaded_tools = await client.get_tools(server_name=server_name)
                added = self._register_tools(loaded_tools, server_name=server_name)
                self._server_statuses.append(
                    MCPServerStatus(
                        name=server_name,
                        transport=transport,
                        connected=True,
                        tool_count=added,
                    )
                )
            except Exception as exc:
                logger.warning("External MCP server '%s' failed: %s", server_name, exc)
                self._server_statuses.append(
                    MCPServerStatus(
                        name=server_name,
                        transport=transport,
                        connected=False,
                        tool_count=0,
                        error=str(exc),
                    )
                )

    def _is_tool_allowed(self, tool_name: str) -> bool:
        if tool_name in self._blocked_tools:
            return False
        if self._allowed_tools and tool_name not in self._allowed_tools:
            return False
        return True

    def _register_tools(self, candidate_tools: list[Any], server_name: str) -> int:
        existing_names = {getattr(tool, "name", "") for tool in self._tools}
        added = 0
        for tool in candidate_tools:
            name = str(getattr(tool, "name", "")).strip()
            if not name or not self._is_tool_allowed(name):
                continue
            if name in existing_names:
                logger.warning(
                    "Skipping duplicate MCP tool '%s' from server '%s'",
                    name,
                    server_name,
                )
                continue
            existing_names.add(name)
            self._tools.append(tool)
            self._tool_infos.append(
                MCPToolInfo(
                    name=name,
                    description=str(getattr(tool, "description", "") or ""),
                    server=server_name,
                    available=True,
                )
            )
            added += 1
        return added

    async def close(self) -> None:
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            except Exception as exc:
                logger.warning("Error closing MCP sessions: %s", exc)
            finally:
                self._exit_stack = None
        self._tools = []
        self._tool_infos = []
        self._server_statuses = []
        self._initialized = False

    def get_tools(self) -> list[Any]:
        return list(self._tools)

    def get_overview(self) -> MCPToolsOverview:
        return MCPToolsOverview(
            enabled=self._enabled,
            builtin_enabled=self._builtin_enabled,
            tools=list(self._tool_infos),
            servers=list(self._server_statuses),
        )
