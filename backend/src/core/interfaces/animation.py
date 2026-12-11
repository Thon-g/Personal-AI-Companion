from abc import ABC, abstractmethod


class BaseAnimationCatalog(ABC):
    """Contract for discovering available avatar animation identifiers."""

    @abstractmethod
    def list_animations(self) -> list[str]:
        pass
