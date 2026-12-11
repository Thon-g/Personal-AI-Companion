from abc import ABC, abstractmethod
from typing import Any, Sequence

from src.domain.models.mcp import MCPToolsOverview


class BaseToolProvider(ABC):
    """Abstract provider managing MCP server sessions and tool discovery."""

    @abstractmethod
    async def setup(self) -> None:
        """Initialize MCP server connections and discover tools."""

    @abstractmethod
    async def close(self) -> None:
        """Close active MCP connections and release resources."""

    @abstractmethod
    def get_tools(self) -> list[Any]:
        """Return framework-compatible bound tools ready for agent execution."""

    @abstractmethod
    def get_overview(self) -> MCPToolsOverview:
        """Return current MCP server statuses and tool metadata."""


class BaseToolRouter(ABC):
    """Abstract dynamic router selecting a compact subset of tools per turn."""

    @abstractmethod
    async def select_tools(
        self,
        query: str,
        tools: Sequence[Any],
        recent_history: Sequence[dict[str, str]] | None = None,
    ) -> list[Any]:
        """Filter available tools down to the most relevant subset for this turn."""
