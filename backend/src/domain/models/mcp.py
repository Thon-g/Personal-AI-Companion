from pydantic import BaseModel, Field


class MCPToolInfo(BaseModel):
    """Metadata describing an available MCP tool."""

    name: str
    description: str
    server: str = "builtin"
    available: bool = True


class MCPServerStatus(BaseModel):
    """Connection status and health info for an MCP server."""

    name: str
    transport: str
    connected: bool
    tool_count: int = 0
    error: str | None = None


class MCPToolsOverview(BaseModel):
    """Aggregated status of MCP tool providers and registered tools."""

    enabled: bool
    builtin_enabled: bool
    tools: list[MCPToolInfo] = Field(default_factory=list)
    servers: list[MCPServerStatus] = Field(default_factory=list)
