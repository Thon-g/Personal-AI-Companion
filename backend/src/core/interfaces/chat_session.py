from abc import ABC, abstractmethod
from typing import Sequence

from src.domain.models.chat_session import (
    ChatMessageMetadata,
    ChatMessageSender,
    ChatSessionStatus,
    ChatSessionSummary,
    PaginatedChatMessages,
    StoredChatMessage,
)


class BaseChatSessionRepository(ABC):
    """Contract for persisting and querying conversation session metadata."""

    @abstractmethod
    async def get_by_id(self, session_id: str) -> ChatSessionSummary | None:
        pass

    @abstractmethod
    async def create(
        self,
        *,
        session_id: str,
        title: str,
        profile_id: str = "local",
        last_mood: str = "neutral",
        affection_points: int = 50,
    ) -> ChatSessionSummary:
        pass

    @abstractmethod
    async def upsert_on_turn(
        self,
        *,
        session_id: str,
        title: str,
        last_mood: str,
        affection_points: int,
        profile_id: str = "local",
    ) -> ChatSessionSummary:
        pass

    @abstractmethod
    async def list_sessions(
        self,
        *,
        status: ChatSessionStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ChatSessionSummary]:
        pass

    @abstractmethod
    async def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        status: ChatSessionStatus | None = None,
    ) -> ChatSessionSummary | None:
        pass

    @abstractmethod
    async def delete_session(self, session_id: str) -> bool:
        pass

    async def backfill_from_checkpoints(self) -> int:
        return 0


class BaseChatMessageRepository(ABC):
    """Contract for persisting and paginating chat turn transcripts."""

    @abstractmethod
    async def append_turn(
        self,
        *,
        session_id: str,
        user_text: str,
        assistant_text: str,
        user_metadata: ChatMessageMetadata | None = None,
        assistant_metadata: ChatMessageMetadata | None = None,
    ) -> tuple[StoredChatMessage, StoredChatMessage]:
        pass

    @abstractmethod
    async def append_messages_batch(
        self,
        *,
        session_id: str,
        items: Sequence[tuple[ChatMessageSender, str, ChatMessageMetadata | None]],
    ) -> list[StoredChatMessage]:
        pass

    @abstractmethod
    async def list_messages(
        self,
        session_id: str,
        *,
        page: int = 1,
        limit: int = 30,
    ) -> PaginatedChatMessages:
        pass

    @abstractmethod
    async def delete_by_session(self, session_id: str) -> int:
        pass
