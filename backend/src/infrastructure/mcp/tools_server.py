import ast
from datetime import datetime, timedelta, timezone, tzinfo
from html.parser import HTMLParser
import ipaddress
import logging
import math
import operator
import re
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx
from mcp.server.fastmcp import FastMCP

from src.core.use_cases.knowledge_use_case import KnowledgeUseCase

logger = logging.getLogger(__name__)

_BINARY_OPERATORS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML parser extracting visible page text."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
        elif lower == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif lower == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = data.strip()
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        else:
            self.text_parts.append(cleaned)


class _DuckDuckGoHTMLParser(HTMLParser):
    """Extracts search result titles, links, and snippets from DuckDuckGo HTML."""

    def __init__(self, max_results: int = 5) -> None:
        super().__init__()
        self._max_results = max_results
        self.results: list[dict[str, str]] = []
        self._in_title_link = False
        self._in_snippet = False
        self._current_title: list[str] = []
        self._current_url = ""
        self._current_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if len(self.results) >= self._max_results:
            return
        attr_map = dict(attrs)
        classes = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            self._in_title_link = True
            self._current_title = []
            self._current_url = attr_map.get("href") or ""
        elif tag in {"a", "div", "span"} and "result__snippet" in classes:
            self._in_snippet = True
            self._current_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title_link:
            self._in_title_link = False
        elif tag in {"a", "div", "span"} and self._in_snippet:
            self._in_snippet = False
            title = " ".join(self._current_title).strip()
            snippet = " ".join(self._current_snippet).strip()
            if title and len(self.results) < self._max_results:
                self.results.append(
                    {
                        "title": title,
                        "url": self._current_url,
                        "snippet": snippet,
                    }
                )
            self._current_title = []
            self._current_url = ""
            self._current_snippet = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        if self._in_title_link:
            self._current_title.append(text)
        elif self._in_snippet:
            self._current_snippet.append(text)


def _resolve_timezone(timezone_name: str) -> tuple[tzinfo, str]:
    clean = timezone_name.strip() or "Asia/Ho_Chi_Minh"
    try:
        return ZoneInfo(clean), clean
    except Exception:
        if clean in {"Asia/Ho_Chi_Minh", "Asia/Saigon", "ICT", "UTC+7"}:
            return timezone(timedelta(hours=7), name=clean), clean
        if clean.upper() == "UTC":
            return timezone.utc, "UTC"
        raise ValueError(f"Unknown timezone: {clean}")


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError("Boolean literals are not supported")
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unsupported identifier: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent out of allowed range")
        return float(_BINARY_OPERATORS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name not in _SAFE_FUNCTIONS or node.keywords:
            raise ValueError(f"Unsupported function call: {func_name}")
        args = [_eval_ast_node(arg) for arg in node.args]
        return float(_SAFE_FUNCTIONS[func_name](*args))
    raise ValueError("Unsupported mathematical expression")


def safe_calculate(expression: str) -> str:
    """Safely evaluate an arithmetic/math expression without Python eval()."""
    clean = expression.strip()
    if not clean or len(clean) > 200:
        raise ValueError("Expression must be 1..200 characters")
    parsed = ast.parse(clean, mode="eval")
    value = _eval_ast_node(parsed)
    if value.is_integer():
        return str(int(value))
    return f"{value:.10g}"


def _validate_public_http_url(raw_url: str) -> str:
    clean = raw_url.strip()
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must start with http:// or https://")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
        raise ValueError("Access to local network addresses is not permitted")
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            raise ValueError("Access to non-public IP addresses is not permitted")
    except ValueError as exc:
        if "not permitted" in str(exc):
            raise
    return clean


def create_builtin_mcp_server(
    knowledge_use_case: KnowledgeUseCase | None = None,
    http_timeout: float = 10.0,
) -> FastMCP:
    """Build the FastMCP server exposing built-in assistant utility and RAG tools."""
    mcp = FastMCP("assistant-builtin-tools", log_level="WARNING")

    @mcp.tool()
    async def get_current_time(timezone_name: str = "Asia/Ho_Chi_Minh") -> str:
        """Get the current local date, weekday, and time for a given timezone."""
        try:
            tz, label = _resolve_timezone(timezone_name)
        except ValueError as exc:
            return str(exc)
        now = datetime.now(tz)
        weekday = _WEEKDAY_NAMES[now.weekday()]
        return f"Current time ({label}): {now.strftime('%Y-%m-%d %H:%M:%S %z')} ({weekday})"

    @mcp.tool()
    async def calculate_expression(expression: str) -> str:
        """Evaluate a mathematical expression safely (e.g. '25 * 4 + sqrt(16)')."""
        try:
            result = safe_calculate(expression)
            return f"{expression.strip()} = {result}"
        except Exception as exc:
            return f"Calculation error: {exc}"

    @mcp.tool()
    async def search_knowledge(query: str, top_k: int = 4) -> str:
        """Search uploaded user documents, CVs, notes, and files in the knowledge base."""
        clean_query = query.strip()
        if not clean_query:
            return "Query must not be empty."
        if knowledge_use_case is None:
            return "Knowledge base is currently not configured."
        clamped_k = max(1, min(int(top_k), 10))
        try:
            results = await knowledge_use_case.search(query=clean_query, top_k=clamped_k)
        except Exception as exc:
            logger.warning("Built-in search_knowledge failed: %s", exc)
            return f"Knowledge search failed: {exc}"

        if not results:
            return "No matching documents found in the knowledge base."

        lines = [
            f"[{idx}] {item.filename} (similarity={item.score:.2f}):\n{item.chunk.content}"
            for idx, item in enumerate(results, start=1)
        ]
        return "\n\n".join(lines)

    @mcp.tool()
    async def fetch_webpage(url: str) -> str:
        """Fetch and extract readable plain text from a public HTTP or HTTPS webpage."""
        try:
            valid_url = _validate_public_http_url(url)
        except ValueError as exc:
            return f"Invalid URL: {exc}"

        try:
            async with httpx.AsyncClient(
                timeout=http_timeout,
                follow_redirects=True,
                headers={"User-Agent": "AssistantMCP/1.0"},
            ) as client:
                response = await client.get(valid_url)
                response.raise_for_status()
        except Exception as exc:
            logger.warning("fetch_webpage error for %s: %s", valid_url, exc)
            return f"Failed to fetch webpage: {exc}"

        extractor = _HTMLTextExtractor()
        extractor.feed(response.text)
        title = " ".join(extractor.title_parts).strip()
        body = re.sub(r"\s+", " ", " ".join(extractor.text_parts)).strip()
        snippet = body[:3500]
        header = f"Title: {title}\nURL: {valid_url}\n\n" if title else f"URL: {valid_url}\n\n"
        return header + (snippet or "(No readable text extracted from page)")

    @mcp.tool()
    async def web_search(query: str, max_results: int = 5) -> str:
        """Search the public web for recent external information."""
        clean_query = query.strip()
        if not clean_query:
            return "Search query must not be empty."
        limit = max(1, min(int(max_results), 8))

        try:
            async with httpx.AsyncClient(
                timeout=http_timeout,
                follow_redirects=True,
                headers={"User-Agent": "AssistantMCP/1.0"},
            ) as client:
                response = await client.get(
                    "https://html.duckduckgo.com/html/",
                    params={"q": clean_query},
                )
        except Exception as exc:
            logger.warning("web_search request failed: %s", exc)
            return f"Web search is currently unavailable: {exc}"

        if response.status_code != 200 or "anomaly-modal" in response.text.lower():
            return "Web search is currently unavailable or rate-limited."

        parser = _DuckDuckGoHTMLParser(max_results=limit)
        parser.feed(response.text)
        if not parser.results:
            return f"No web results found for: {clean_query}"

        lines = [
            f"[{idx}] {item['title']}\nURL: {item['url']}\n{item['snippet']}"
            for idx, item in enumerate(parser.results, start=1)
        ]
        return "\n\n".join(lines)

    return mcp


if __name__ == "__main__":
    create_builtin_mcp_server().run(transport="stdio")
