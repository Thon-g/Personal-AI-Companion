from collections.abc import Awaitable, Callable, Sequence
import re
from uuid import uuid4

from src.core.interfaces.chat_session import (
    BaseChatMessageRepository,
    BaseChatSessionRepository,
)
from src.domain.models.chat_session import (
    ChatMessageMetadata,
    ChatMessageSender,
    ChatSessionStatus,
    ChatSessionSummary,
    PaginatedChatMessages,
    StoredChatMessage,
)

DEFAULT_SESSION_TITLE = "Cuộc trò chuyện mới"


def build_session_title(first_message: str, max_length: int = 50) -> str:
    """Build a concise single-line session title from the opening user message."""
    normalized = re.sub(r"\s+", " ", (first_message or "")).strip()
    if not normalized:
        return DEFAULT_SESSION_TITLE
    if len(normalized) <= max_length:
        return normalized
    clipped = normalized[: max(1, max_length - 3)].rstrip()
    if " " in clipped:
        word_boundary = clipped.rsplit(" ", 1)[0].strip()
        if len(word_boundary) >= max(8, max_length // 3):
            clipped = word_boundary
    return f"{clipped}..."


class ChatSessionUseCase:
    """Application layer orchestrating CQRS queries and commands for persistent chat sessions."""

    def __init__(
        self,
        session_repository: BaseChatSessionRepository,
        message_repository: BaseChatMessageRepository,
        reset_thread_fn: Callable[[str], Awaitable[None]] | None = None,
        initial_affection_points: int = 50,
    ):
        self._session_repo = session_repository
        self._message_repo = message_repository
        self._reset_thread_fn = reset_thread_fn
        self._initial_affection_points = int(initial_affection_points)

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        clean = (session_id or "").strip()
        if not clean:
            raise ValueError("session_id must not be blank")
        return clean

    async def list_sessions(
        self,
        *,
        status: ChatSessionStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ChatSessionSummary]:
        await self._session_repo.backfill_from_checkpoints()
        return await self._session_repo.list_sessions(
            status=status,
            limit=limit,
            offset=offset,
        )

    async def get_session(self, session_id: str) -> ChatSessionSummary | None:
        clean_id = self._validate_session_id(session_id)
        return await self._session_repo.get_by_id(clean_id)

    async def get_history(
        self,
        session_id: str,
        *,
        page: int = 1,
        limit: int = 30,
    ) -> PaginatedChatMessages:
        clean_id = self._validate_session_id(session_id)
        if page < 1:
            raise ValueError("page must be greater than or equal to 1")
        if limit < 1 or limit > 200:
            raise ValueError("limit must be between 1 and 200")

        existing = await self._session_repo.get_by_id(clean_id)
        if existing is None:
            raise LookupError(f"Chat session not found: {clean_id}")

        return await self._message_repo.list_messages(
            clean_id,
            page=page,
            limit=limit,
        )

    async def create_session(
        self,
        *,
        title: str | None = None,
        profile_id: str = "local",
        session_id: str | None = None,
    ) -> ChatSessionSummary:
        resolved_id = (session_id or "").strip() or str(uuid4())
        clean_title = re.sub(r"\s+", " ", (title or "")).strip()[:80]
        resolved_title = clean_title or DEFAULT_SESSION_TITLE
        return await self._session_repo.create(
            session_id=resolved_id,
            title=resolved_title,
            profile_id=(profile_id or "local").strip() or "local",
            last_mood="neutral",
            affection_points=self._initial_affection_points,
        )

    async def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        status: ChatSessionStatus | None = None,
    ) -> ChatSessionSummary:
        clean_id = self._validate_session_id(session_id)
        clean_title: str | None = None
        if title is not None:
            clean_title = re.sub(r"\s+", " ", title).strip()[:120]
            if not clean_title:
                raise ValueError("title must not be blank")
        if clean_title is None and status is None:
            raise ValueError("At least one field (title or status) must be provided")

        updated = await self._session_repo.update_session(
            clean_id,
            title=clean_title,
            status=status,
        )
        if updated is None:
            raise LookupError(f"Chat session not found: {clean_id}")
        return updated

    async def record_turn(
        self,
        *,
        session_id: str,
        user_text: str,
        assistant_text: str,
        metadata: ChatMessageMetadata | None = None,
        profile_id: str = "local",
    ) -> tuple[ChatSessionSummary, tuple[StoredChatMessage, StoredChatMessage]]:
        clean_id = self._validate_session_id(session_id)
        clean_user = (user_text or "").strip()
        clean_assistant = (assistant_text or "").strip()
        if not clean_user:
            raise ValueError("user_text must not be empty")
        if not clean_assistant:
            raise ValueError("assistant_text must not be empty")

        meta = metadata or ChatMessageMetadata(
            affection_points=self._initial_affection_points
        )
        existing = await self._session_repo.get_by_id(clean_id)
        generated_title = build_session_title(clean_user)
        if existing is None:
            resolved_title = generated_title
        elif (
            existing.message_count == 0
            and existing.title in {DEFAULT_SESSION_TITLE, "Phiên mặc định", ""}
        ):
            resolved_title = generated_title
        else:
            resolved_title = existing.title

        await self._session_repo.upsert_on_turn(
            session_id=clean_id,
            title=resolved_title,
            last_mood=meta.assistant_mood,
            affection_points=meta.affection_points,
            profile_id=(profile_id or "local").strip() or "local",
        )
        user_meta = ChatMessageMetadata(
            source=meta.source,
            provider=meta.provider,
            model=meta.model,
            affection_points=meta.affection_points,
            relationship_tier=meta.relationship_tier,
        )
        user_msg, assistant_msg = await self._message_repo.append_turn(
            session_id=clean_id,
            user_text=clean_user,
            assistant_text=clean_assistant,
            user_metadata=user_meta,
            assistant_metadata=meta,
        )
        refreshed = await self._session_repo.get_by_id(clean_id)
        assert refreshed is not None
        return refreshed, (user_msg, assistant_msg)

    async def delete_session(
        self,
        session_id: str,
        *,
        delete_graph_state: bool = True,
    ) -> bool:
        clean_id = self._validate_session_id(session_id)
        if delete_graph_state and self._reset_thread_fn is not None:
            await self._reset_thread_fn(clean_id)
        await self._message_repo.delete_by_session(clean_id)
        return await self._session_repo.delete_session(clean_id)

    async def migrate_guest_messages(
        self,
        items: Sequence[tuple[ChatMessageSender, str]],
        *,
        title: str | None = None,
        profile_id: str = "local",
    ) -> tuple[ChatSessionSummary, list[StoredChatMessage]]:
        cleaned_items: list[tuple[ChatMessageSender, str, ChatMessageMetadata | None]] = []
        first_user_text = ""
        for sender, raw_content in items:
            content = (raw_content or "").strip()
            if not content:
                continue
            if sender == ChatMessageSender.USER and not first_user_text:
                first_user_text = content
            cleaned_items.append((sender, content, ChatMessageMetadata(source="text")))

        if not cleaned_items:
            raise ValueError("No valid messages to migrate")

        resolved_title = (
            re.sub(r"\s+", " ", (title or "")).strip()[:80]
            or build_session_title(first_user_text)
        )
        created = await self.create_session(
            title=resolved_title,
            profile_id=profile_id,
        )
        saved = await self._message_repo.append_messages_batch(
            session_id=created.session_id,
            items=cleaned_items,
        )
        refreshed = await self._session_repo.get_by_id(created.session_id)
        assert refreshed is not None
        return refreshed, saved
