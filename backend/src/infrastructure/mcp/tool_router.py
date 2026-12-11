import logging
from typing import Any, Sequence

from src.core.interfaces.judge import BaseJudgeService
from src.core.interfaces.mcp import BaseToolRouter

logger = logging.getLogger(__name__)


class LayaToolRouter(BaseToolRouter):
    """Uses Laya Judge to skip tools on casual chat and shortlist top-K relevant tools."""

    def __init__(
        self,
        judge_service: BaseJudgeService,
        max_active_tools: int = 3,
        enabled: bool = True,
    ):
        self._judge_service = judge_service
        self._max_active_tools = max(1, int(max_active_tools))
        self._enabled = enabled

    async def select_tools(
        self,
        query: str,
        tools: Sequence[Any],
        recent_history: Sequence[dict[str, str]] | None = None,
    ) -> list[Any]:
        all_tools = list(tools)
        if not all_tools:
            return []
        if not self._enabled:
            return all_tools

        tool_by_name = {
            str(getattr(tool, "name", "")): tool
            for tool in all_tools
            if getattr(tool, "name", "")
        }
        descriptions = {
            name: str(getattr(tool, "description", "") or name)
            for name, tool in tool_by_name.items()
        }
        try:
            selected_names = await self._judge_service.shortlist_tools(
                query=query,
                tool_descriptions=descriptions,
                recent_history=list(recent_history) if recent_history else None,
                max_tools=self._max_active_tools,
            )
        except Exception as exc:
            logger.warning("LayaToolRouter failed; falling back to all tools: %s", exc)
            return all_tools[: self._max_active_tools]

        return [
            tool_by_name[name]
            for name in selected_names
            if name in tool_by_name
        ]
