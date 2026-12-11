import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from mcp.types import CallToolResult, TextContent

from src.agent.nodes.helpers import extract_message_text
from src.core.interfaces.mcp import BaseToolProvider
from src.di.container import get_tool_provider
from src.domain.models.mcp import MCPServerStatus, MCPToolInfo, MCPToolsOverview
from src.domain.models.memory import KnowledgeChunk, KnowledgeSearchResult
from src.infrastructure.judge.laya_judge_service import LayaJudgeService
from src.infrastructure.mcp.mcp_manager import (
    MCPToolManager,
    OutputLimitToolInterceptor,
    parse_mcp_servers_config,
)
from src.infrastructure.mcp.tool_router import LayaToolRouter
from src.infrastructure.mcp.tools_server import create_builtin_mcp_server, safe_calculate
from src.main import app


class FakeLayaToolAgent:
    def __init__(self, response: dict | None = None, error: Exception | None = None):
        self.response = response or {}
        self.error = error
        self.calls: list[tuple[dict, dict]] = []

    def predict(self, state: dict, questions: dict) -> dict:
        self.calls.append((state, questions))
        if self.error is not None:
            raise self.error
        return self.response


class TestMCPToolsAndManager(unittest.IsolatedAsyncioTestCase):
    async def test_builtin_mcp_server_setup_invocation_and_close(self):
        mock_knowledge = AsyncMock()
        mock_knowledge.search.return_value = [
            KnowledgeSearchResult(
                chunk=KnowledgeChunk(
                    document_id="doc-1",
                    chunk_index=0,
                    content="Sinh vien nganh Cong nghe thong tin, du an Java Spring Boot.",
                ),
                filename="cv_thong.pdf",
                score=0.91,
            )
        ]
        manager = MCPToolManager(
            enabled=True,
            builtin_enabled=True,
            builtin_server_factory=lambda: create_builtin_mcp_server(
                knowledge_use_case=mock_knowledge
            ),
        )
        await manager.setup()
        try:
            tools = {tool.name: tool for tool in manager.get_tools()}
            self.assertEqual(
                set(tools.keys()),
                {
                    "get_current_time",
                    "calculate_expression",
                    "search_knowledge",
                    "fetch_webpage",
                    "web_search",
                },
            )

            time_out = extract_message_text(
                await tools["get_current_time"].ainvoke({"timezone_name": "Asia/Ho_Chi_Minh"})
            )
            self.assertIn("Asia/Ho_Chi_Minh", time_out)

            calc_out = extract_message_text(
                await tools["calculate_expression"].ainvoke({"expression": "(12 + 8) * 3"})
            )
            self.assertIn("= 60", calc_out)

            bad_calc_out = extract_message_text(
                await tools["calculate_expression"].ainvoke({"expression": "__import__('os')"})
            )
            self.assertIn("Calculation error", bad_calc_out)

            rag_out = extract_message_text(
                await tools["search_knowledge"].ainvoke({"query": "nganh hoc Java", "top_k": 3})
            )
            self.assertIn("cv_thong.pdf", rag_out)
            self.assertIn("Cong nghe thong tin", rag_out)
            mock_knowledge.search.assert_awaited_once_with(query="nganh hoc Java", top_k=3)

            ssrf_out = extract_message_text(
                await tools["fetch_webpage"].ainvoke({"url": "http://127.0.0.1:8000/secret"})
            )
            self.assertIn("not permitted", ssrf_out)

            overview = manager.get_overview()
            self.assertTrue(overview.enabled)
            self.assertEqual(len(overview.tools), 5)
            self.assertTrue(overview.servers[0].connected)
            self.assertEqual(overview.servers[0].tool_count, 5)
        finally:
            await manager.close()

        self.assertEqual(manager.get_tools(), [])

    async def test_whitelist_blacklist_and_disabled_modes(self):
        disabled_mgr = MCPToolManager(
            enabled=False,
            builtin_enabled=True,
            builtin_server_factory=lambda: create_builtin_mcp_server(),
        )
        await disabled_mgr.setup()
        self.assertEqual(disabled_mgr.get_tools(), [])
        await disabled_mgr.close()

        filtered_mgr = MCPToolManager(
            enabled=True,
            builtin_enabled=True,
            builtin_server_factory=lambda: create_builtin_mcp_server(),
            allowed_tools="get_current_time,calculate_expression,web_search",
            blocked_tools="web_search",
        )
        await filtered_mgr.setup()
        try:
            names = [tool.name for tool in filtered_mgr.get_tools()]
            self.assertEqual(set(names), {"get_current_time", "calculate_expression"})
        finally:
            await filtered_mgr.close()

    async def test_invalid_external_servers_do_not_break_builtin_tools(self):
        manager = MCPToolManager(
            enabled=True,
            builtin_enabled=True,
            builtin_server_factory=lambda: create_builtin_mcp_server(),
            servers_json="{not-valid-json",
        )
        await manager.setup()
        try:
            tools = [tool.name for tool in manager.get_tools()]
            self.assertEqual(len(tools), 5)
            overview = manager.get_overview()
            statuses = {srv.name: srv for srv in overview.servers}
            self.assertTrue(statuses["builtin"].connected)
            self.assertFalse(statuses["external_config"].connected)
            self.assertIn("Invalid MCP_SERVERS_JSON", statuses["external_config"].error or "")
        finally:
            await manager.close()

    async def test_output_limit_interceptor_truncates_large_results(self):
        interceptor = OutputLimitToolInterceptor(max_chars=220)
        request = MCPToolCallRequest(
            name="search_knowledge",
            args={"query": "test"},
            server_name="builtin",
        )

        async def handle_call_result(_req: MCPToolCallRequest) -> CallToolResult:
            return CallToolResult(
                content=[TextContent(type="text", text="A" * 500)]
            )

        res = await interceptor(request, handle_call_result)
        self.assertIsInstance(res, CallToolResult)
        assert isinstance(res, CallToolResult)
        self.assertIn("...[truncated]", res.content[0].text)
        self.assertLess(len(res.content[0].text), 250)

        async def handle_tool_message(_req: MCPToolCallRequest) -> ToolMessage:
            return ToolMessage(content="B" * 500, tool_call_id="call_1", name="search")

        msg_res = await interceptor(request, handle_tool_message)
        self.assertIsInstance(msg_res, ToolMessage)
        assert isinstance(msg_res, ToolMessage)
        self.assertIn("...[truncated]", msg_res.content)

    def test_parse_mcp_servers_config_and_safe_calculate(self):
        self.assertEqual(parse_mcp_servers_config("{}"), {})
        self.assertEqual(
            parse_mcp_servers_config('{"fs": {"transport": "stdio", "command": "node"}}'),
            {"fs": {"transport": "stdio", "command": "node"}},
        )
        with self.assertRaises(ValueError):
            parse_mcp_servers_config("[1, 2, 3]")
        self.assertEqual(safe_calculate("sqrt(16) + 2**3"), "12")
        with self.assertRaises(ValueError):
            safe_calculate("2 ** 5000")


class TestLayaToolRouter(unittest.IsolatedAsyncioTestCase):
    async def test_router_skips_tools_when_needs_tool_below_threshold(self):
        fake_agent = FakeLayaToolAgent(
            response={
                "answers": {
                    "needs_tool": {"type": "noul", "noul": 0.08},
                    "relevant_tool": {
                        "type": "choice",
                        "choice": "get_current_time",
                        "probabilities": {"get_current_time": 0.7, "web_search": 0.3},
                    },
                }
            }
        )
        judge = LayaJudgeService(model_id_or_path="dummy", agent=fake_agent)
        router = LayaToolRouter(judge_service=judge, max_active_tools=2, enabled=True)
        tools = [
            SimpleNamespace(name="get_current_time", description="Get time"),
            SimpleNamespace(name="web_search", description="Search web"),
            SimpleNamespace(name="calculate_expression", description="Math"),
        ]

        selected = await router.select_tools("Chao Sora, hom nay ban vui khong?", tools)
        self.assertEqual(selected, [])

    async def test_router_shortlists_top_ranked_tools_up_to_limit(self):
        fake_agent = FakeLayaToolAgent(
            response={
                "answers": {
                    "needs_tool": {"type": "noul", "noul": 0.94},
                    "relevant_tool": {
                        "type": "choice",
                        "choice": "calculate_expression",
                        "probabilities": {
                            "calculate_expression": 0.65,
                            "search_knowledge": 0.25,
                            "get_current_time": 0.08,
                            "web_search": 0.02,
                        },
                    },
                }
            }
        )
        judge = LayaJudgeService(model_id_or_path="dummy", agent=fake_agent)
        router = LayaToolRouter(judge_service=judge, max_active_tools=2, enabled=True)
        tools = [
            SimpleNamespace(name="get_current_time", description="Get time"),
            SimpleNamespace(name="web_search", description="Search web"),
            SimpleNamespace(name="calculate_expression", description="Compute math"),
            SimpleNamespace(name="search_knowledge", description="Search docs"),
        ]

        selected = await router.select_tools("Tinh 25*4 giup minh", tools)
        self.assertEqual(
            [t.name for t in selected],
            ["calculate_expression", "search_knowledge"],
        )


class TestAgentToolsEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_get_agent_tools_returns_overview(self):
        mock_provider = AsyncMock(spec=BaseToolProvider)
        mock_provider.get_overview = lambda: MCPToolsOverview(
            enabled=True,
            builtin_enabled=True,
            tools=[
                MCPToolInfo(
                    name="get_current_time",
                    description="Get current time",
                    server="builtin",
                )
            ],
            servers=[
                MCPServerStatus(
                    name="builtin",
                    transport="memory",
                    connected=True,
                    tool_count=1,
                )
            ],
        )
        app.dependency_overrides[get_tool_provider] = lambda: mock_provider

        response = self.client.get("/api/agent/tools")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["enabled"])
        self.assertEqual(payload["tools"][0]["name"], "get_current_time")
        self.assertEqual(payload["servers"][0]["transport"], "memory")


if __name__ == "__main__":
    unittest.main()
