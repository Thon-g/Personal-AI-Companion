import asyncio
from datetime import datetime, timezone
import logging
from typing import Any, Sequence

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
from src.infrastructure.db.postgres_manager import PostgresDatabaseManager
from src.infrastructure.vector_store.helpers import (
    parse_json_metadata,
    serialize_json_metadata,
)

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _row_to_session(row: Any) -> ChatSessionSummary:
    return ChatSessionSummary(
        session_id=str(row["session_id"]),
        profile_id=str(row["profile_id"]),
        title=str(row["title"]),
        status=ChatSessionStatus(str(row["status"])),
        last_mood=str(row["last_mood"]),
        affection_points=int(row["affection_points"]),
        message_count=int(row["message_count"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_message(row: Any) -> StoredChatMessage:
    raw_meta = parse_json_metadata(row["metadata"])
    return StoredChatMessage(
        id=int(row["id"]),
        session_id=str(row["session_id"]),
        sender_type=ChatMessageSender(str(row["sender_type"])),
        content=str(row["content"]),
        metadata=ChatMessageMetadata.model_validate(raw_meta),
        created_at=row["created_at"],
    )


def _checkpoint_fallback_title(thread_id: str) -> str:
    clean = thread_id.strip()
    if clean == "default":
        return "Phiên mặc định"
    return f"Phiên {clean[:8]}"


class PostgresChatSessionRepository(
    BaseChatSessionRepository, BaseChatMessageRepository
):
    """PostgreSQL-backed session catalog and paginated transcript store via asyncpg."""

    def __init__(self, db_manager: PostgresDatabaseManager):
        self._db_manager = db_manager
        self._backfilled = False
        self._backfill_lock = asyncio.Lock()

    async def get_by_id(self, session_id: str) -> ChatSessionSummary | None:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    s.session_id,
                    s.profile_id,
                    s.title,
                    s.status,
                    s.last_mood,
                    s.affection_points,
                    COALESCE(m.cnt, 0)::int AS message_count,
                    s.created_at,
                    s.updated_at
                FROM chat_sessions s
                LEFT JOIN (
                    SELECT session_id, COUNT(*)::int AS cnt
                    FROM chat_messages
                    WHERE session_id = $1
                    GROUP BY session_id
                ) m ON m.session_id = s.session_id
                WHERE s.session_id = $1
                """,
                session_id,
            )
        return _row_to_session(row) if row is not None else None

    async def create(
        self,
        *,
        session_id: str,
        title: str,
        profile_id: str = "local",
        last_mood: str = "neutral",
        affection_points: int = 50,
    ) -> ChatSessionSummary:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO chat_sessions
                    (session_id, profile_id, title, status, last_mood, affection_points)
                VALUES ($1, $2, $3, 'active', $4, $5)
                ON CONFLICT (session_id) DO UPDATE
                SET updated_at = NOW()
                """,
                session_id,
                profile_id,
                title,
                last_mood,
                affection_points,
            )
        created = await self.get_by_id(session_id)
        if created is None:
            raise RuntimeError(f"Failed to persist chat session: {session_id}")
        return created

    async def upsert_on_turn(
        self,
        *,
        session_id: str,
        title: str,
        last_mood: str,
        affection_points: int,
        profile_id: str = "local",
    ) -> ChatSessionSummary:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO chat_sessions
                    (session_id, profile_id, title, status, last_mood, affection_points)
                VALUES ($1, $2, $3, 'active', $4, $5)
                ON CONFLICT (session_id) DO UPDATE
                SET title = EXCLUDED.title,
                    status = 'active',
                    last_mood = EXCLUDED.last_mood,
                    affection_points = EXCLUDED.affection_points,
                    updated_at = NOW()
                """,
                session_id,
                profile_id,
                title,
                last_mood,
                affection_points,
            )
        updated = await self.get_by_id(session_id)
        if updated is None:
            raise RuntimeError(f"Failed to upsert chat session: {session_id}")
        return updated

    async def list_sessions(
        self,
        *,
        status: ChatSessionStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ChatSessionSummary]:
        safe_limit = max(1, min(200, int(limit)))
        safe_offset = max(0, int(offset))
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            if status is not None:
                rows = await conn.fetch(
                    """
                    SELECT
                        s.session_id,
                        s.profile_id,
                        s.title,
                        s.status,
                        s.last_mood,
                        s.affection_points,
                        COALESCE(m.cnt, 0)::int AS message_count,
                        s.created_at,
                        s.updated_at
                    FROM chat_sessions s
                    LEFT JOIN (
                        SELECT session_id, COUNT(*)::int AS cnt
                        FROM chat_messages
                        GROUP BY session_id
                    ) m ON m.session_id = s.session_id
                    WHERE s.status = $1
                    ORDER BY s.updated_at DESC, s.created_at DESC
                    LIMIT $2 OFFSET $3
                    """,
                    status.value,
                    safe_limit,
                    safe_offset,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT
                        s.session_id,
                        s.profile_id,
                        s.title,
                        s.status,
                        s.last_mood,
                        s.affection_points,
                        COALESCE(m.cnt, 0)::int AS message_count,
                        s.created_at,
                        s.updated_at
                    FROM chat_sessions s
                    LEFT JOIN (
                        SELECT session_id, COUNT(*)::int AS cnt
                        FROM chat_messages
                        GROUP BY session_id
                    ) m ON m.session_id = s.session_id
                    ORDER BY s.updated_at DESC, s.created_at DESC
                    LIMIT $1 OFFSET $2
                    """,
                    safe_limit,
                    safe_offset,
                )
        return [_row_to_session(row) for row in rows]

    async def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        status: ChatSessionStatus | None = None,
    ) -> ChatSessionSummary | None:
        set_clauses: list[str] = ["updated_at = NOW()"]
        params: list[Any] = [session_id]
        idx = 2
        if title is not None:
            set_clauses.append(f"title = ${idx}")
            params.append(title)
            idx += 1
        if status is not None:
            set_clauses.append(f"status = ${idx}")
            params.append(status.value)
            idx += 1

        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE chat_sessions
                SET {', '.join(set_clauses)}
                WHERE session_id = $1
                RETURNING session_id
                """,
                *params,
            )
        if row is None:
            return None
        return await self.get_by_id(session_id)

    async def delete_session(self, session_id: str) -> bool:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "DELETE FROM chat_messages WHERE session_id = $1",
                    session_id,
                )
                deleted = await conn.fetchrow(
                    """
                    DELETE FROM chat_sessions
                    WHERE session_id = $1
                    RETURNING session_id
                    """,
                    session_id,
                )
        return deleted is not None

    async def backfill_from_checkpoints(self) -> int:
        if self._backfilled:
            return 0
        async with self._backfill_lock:
            if self._backfilled:
                return 0
            inserted = 0
            pool = await self._db_manager.get_pool()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT DISTINCT c.thread_id
                    FROM langgraph_checkpoints c
                    LEFT JOIN chat_sessions s ON s.session_id = c.thread_id
                    WHERE s.session_id IS NULL
                      AND c.thread_id IS NOT NULL
                      AND BTRIM(c.thread_id) <> ''
                    """
                )
                for row in rows:
                    tid = str(row["thread_id"]).strip()
                    if not tid:
                        continue
                    res = await conn.execute(
                        """
                        INSERT INTO chat_sessions (session_id, title, status)
                        VALUES ($1, $2, 'active')
                        ON CONFLICT (session_id) DO NOTHING
                        """,
                        tid,
                        _checkpoint_fallback_title(tid),
                    )
                    if res.endswith(" 1"):
                        inserted += 1
            self._backfilled = True
            return inserted

    async def _ensure_session_row_in_tx(self, conn: Any, session_id: str) -> None:
        await conn.execute(
            """
            INSERT INTO chat_sessions (session_id, title, status)
            VALUES ($1, $2, 'active')
            ON CONFLICT (session_id) DO UPDATE
            SET updated_at = NOW()
            """,
            session_id,
            _checkpoint_fallback_title(session_id),
        )

    async def append_turn(
        self,
        *,
        session_id: str,
        user_text: str,
        assistant_text: str,
        user_metadata: ChatMessageMetadata | None = None,
        assistant_metadata: ChatMessageMetadata | None = None,
    ) -> tuple[StoredChatMessage, StoredChatMessage]:
        items = [
            (
                ChatMessageSender.USER,
                user_text,
                user_metadata or ChatMessageMetadata(),
            ),
            (
                ChatMessageSender.ASSISTANT,
                assistant_text,
                assistant_metadata or ChatMessageMetadata(),
            ),
        ]
        saved = await self.append_messages_batch(session_id=session_id, items=items)
        return saved[0], saved[1]

    async def append_messages_batch(
        self,
        *,
        session_id: str,
        items: Sequence[tuple[ChatMessageSender, str, ChatMessageMetadata | None]],
    ) -> list[StoredChatMessage]:
        if not items:
            return []
        pool = await self._db_manager.get_pool()
        saved: list[StoredChatMessage] = []
        async with pool.acquire() as conn:
            async with conn.transaction():
                await self._ensure_session_row_in_tx(conn, session_id)
                for sender, content, meta in items:
                    resolved_meta = meta or ChatMessageMetadata()
                    row = await conn.fetchrow(
                        """
                        INSERT INTO chat_messages (session_id, sender_type, content, metadata)
                        VALUES ($1, $2, $3, $4::jsonb)
                        RETURNING id, session_id, sender_type, content, metadata, created_at
                        """,
                        session_id,
                        sender.value,
                        content,
                        serialize_json_metadata(resolved_meta.model_dump()),
                    )
                    saved.append(_row_to_message(row))
        return saved

    async def list_messages(
        self,
        session_id: str,
        *,
        page: int = 1,
        limit: int = 30,
    ) -> PaginatedChatMessages:
        safe_page = max(1, int(page))
        safe_limit = max(1, min(200, int(limit)))
        offset = (safe_page - 1) * safe_limit
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            total_count = int(
                await conn.fetchval(
                    "SELECT COUNT(*) FROM chat_messages WHERE session_id = $1",
                    session_id,
                )
                or 0
            )
            rows = await conn.fetch(
                """
                SELECT id, session_id, sender_type, content, metadata, created_at
                FROM chat_messages
                WHERE session_id = $1
                ORDER BY created_at DESC, id DESC
                LIMIT $2 OFFSET $3
                """,
                session_id,
                safe_limit,
                offset,
            )

        ordered = [_row_to_message(row) for row in reversed(rows)]
        has_more = (offset + len(ordered)) < total_count
        return PaginatedChatMessages(
            session_id=session_id,
            messages=ordered,
            page=safe_page,
            limit=safe_limit,
            total_count=total_count,
            has_more=has_more,
        )

    async def delete_by_session(self, session_id: str) -> int:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM chat_messages WHERE session_id = $1",
                session_id,
            )
        parts = str(result).split()
        if parts and parts[-1].isdigit():
            return int(parts[-1])
        return 0


class InMemoryChatSessionRepository(
    BaseChatSessionRepository, BaseChatMessageRepository
):
    """Thread-safe in-memory session and transcript store for offline/memory mode."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._sessions: dict[str, ChatSessionSummary] = {}
        self._messages: dict[str, list[StoredChatMessage]] = {}
        self._next_id = 1

    async def get_by_id(self, session_id: str) -> ChatSessionSummary | None:
        async with self._lock:
            item = self._sessions.get(session_id)
            if item is None:
                return None
            return item.model_copy(
                update={"message_count": len(self._messages.get(session_id, []))}
            )

    async def create(
        self,
        *,
        session_id: str,
        title: str,
        profile_id: str = "local",
        last_mood: str = "neutral",
        affection_points: int = 50,
    ) -> ChatSessionSummary:
        now = _utc_now()
        async with self._lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                updated = existing.model_copy(
                    update={
                        "updated_at": now,
                        "message_count": len(self._messages.get(session_id, [])),
                    }
                )
                self._sessions[session_id] = updated
                return updated
            summary = ChatSessionSummary(
                session_id=session_id,
                profile_id=profile_id,
                title=title,
                status=ChatSessionStatus.ACTIVE,
                last_mood=last_mood,
                affection_points=affection_points,
                message_count=0,
                created_at=now,
                updated_at=now,
            )
            self._sessions[session_id] = summary
            self._messages.setdefault(session_id, [])
            return summary

    async def upsert_on_turn(
        self,
        *,
        session_id: str,
        title: str,
        last_mood: str,
        affection_points: int,
        profile_id: str = "local",
    ) -> ChatSessionSummary:
        now = _utc_now()
        async with self._lock:
            existing = self._sessions.get(session_id)
            msg_count = len(self._messages.get(session_id, []))
            if existing is None:
                summary = ChatSessionSummary(
                    session_id=session_id,
                    profile_id=profile_id,
                    title=title,
                    status=ChatSessionStatus.ACTIVE,
                    last_mood=last_mood,
                    affection_points=affection_points,
                    message_count=msg_count,
                    created_at=now,
                    updated_at=now,
                )
            else:
                summary = existing.model_copy(
                    update={
                        "title": title,
                        "status": ChatSessionStatus.ACTIVE,
                        "last_mood": last_mood,
                        "affection_points": affection_points,
                        "message_count": msg_count,
                        "updated_at": now,
                    }
                )
            self._sessions[session_id] = summary
            self._messages.setdefault(session_id, [])
            return summary

    async def list_sessions(
        self,
        *,
        status: ChatSessionStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ChatSessionSummary]:
        safe_limit = max(1, min(200, int(limit)))
        safe_offset = max(0, int(offset))
        async with self._lock:
            items = [
                item.model_copy(
                    update={"message_count": len(self._messages.get(sid, []))}
                )
                for sid, item in self._sessions.items()
                if status is None or item.status == status
            ]
        items.sort(key=lambda item: (item.updated_at, item.created_at), reverse=True)
        return items[safe_offset : safe_offset + safe_limit]

    async def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        status: ChatSessionStatus | None = None,
    ) -> ChatSessionSummary | None:
        async with self._lock:
            existing = self._sessions.get(session_id)
            if existing is None:
                return None
            updates: dict[str, Any] = {
                "updated_at": _utc_now(),
                "message_count": len(self._messages.get(session_id, [])),
            }
            if title is not None:
                updates["title"] = title
            if status is not None:
                updates["status"] = status
            updated = existing.model_copy(update=updates)
            self._sessions[session_id] = updated
            return updated

    async def delete_session(self, session_id: str) -> bool:
        async with self._lock:
            self._messages.pop(session_id, None)
            existed = self._sessions.pop(session_id, None) is not None
        return existed

    async def append_turn(
        self,
        *,
        session_id: str,
        user_text: str,
        assistant_text: str,
        user_metadata: ChatMessageMetadata | None = None,
        assistant_metadata: ChatMessageMetadata | None = None,
    ) -> tuple[StoredChatMessage, StoredChatMessage]:
        items = [
            (
                ChatMessageSender.USER,
                user_text,
                user_metadata or ChatMessageMetadata(),
            ),
            (
                ChatMessageSender.ASSISTANT,
                assistant_text,
                assistant_metadata or ChatMessageMetadata(),
            ),
        ]
        saved = await self.append_messages_batch(session_id=session_id, items=items)
        return saved[0], saved[1]

    async def append_messages_batch(
        self,
        *,
        session_id: str,
        items: Sequence[tuple[ChatMessageSender, str, ChatMessageMetadata | None]],
    ) -> list[StoredChatMessage]:
        if not items:
            return []
        async with self._lock:
            now = _utc_now()
            if session_id not in self._sessions:
                self._sessions[session_id] = ChatSessionSummary(
                    session_id=session_id,
                    title=_checkpoint_fallback_title(session_id),
                    created_at=now,
                    updated_at=now,
                )
            bucket = self._messages.setdefault(session_id, [])
            created: list[StoredChatMessage] = []
            for sender, content, meta in items:
                msg = StoredChatMessage(
                    id=self._next_id,
                    session_id=session_id,
                    sender_type=sender,
                    content=content,
                    metadata=meta or ChatMessageMetadata(),
                    created_at=_utc_now(),
                )
                self._next_id += 1
                bucket.append(msg)
                created.append(msg)
            self._sessions[session_id] = self._sessions[session_id].model_copy(
                update={"updated_at": _utc_now(), "message_count": len(bucket)}
            )
            return created

    async def list_messages(
        self,
        session_id: str,
        *,
        page: int = 1,
        limit: int = 30,
    ) -> PaginatedChatMessages:
        safe_page = max(1, int(page))
        safe_limit = max(1, min(200, int(limit)))
        offset = (safe_page - 1) * safe_limit
        async with self._lock:
            bucket = list(self._messages.get(session_id, []))
        total_count = len(bucket)
        if offset >= total_count:
            page_items: list[StoredChatMessage] = []
        else:
            end_idx = total_count - offset
            start_idx = max(0, end_idx - safe_limit)
            page_items = bucket[start_idx:end_idx]
        has_more = (offset + len(page_items)) < total_count
        return PaginatedChatMessages(
            session_id=session_id,
            messages=page_items,
            page=safe_page,
            limit=safe_limit,
            total_count=total_count,
            has_more=has_more,
        )

    async def delete_by_session(self, session_id: str) -> int:
        async with self._lock:
            bucket = self._messages.pop(session_id, [])
            if session_id in self._sessions:
                self._sessions[session_id] = self._sessions[session_id].model_copy(
                    update={"message_count": 0, "updated_at": _utc_now()}
                )
            return len(bucket)
