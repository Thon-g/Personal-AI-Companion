from abc import ABC, abstractmethod
from src.domain.models.assistant import EmotionEvaluation, JudgeContext


class BaseJudgeService(ABC):
    """Contract for fast decision, emotion classification, and scoring judges."""

    @abstractmethod
    async def evaluate(self, context: JudgeContext) -> EmotionEvaluation:
        pass

    async def warmup(self) -> None:
        return None

    async def score_importance(self, text: str) -> float:
        return 0.5

    async def shortlist_tools(
        self,
        query: str,
        tool_descriptions: dict[str, str],
        recent_history: list[dict[str, str]] | None = None,
        max_tools: int = 3,
    ) -> list[str]:
        return list(tool_descriptions.keys())[: max(0, max_tools)]
