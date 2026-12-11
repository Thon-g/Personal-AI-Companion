from typing import Sequence
from uuid import uuid4

from src.core.interfaces.memory import BaseMemoryRepository
from src.domain.models.memory import MemoryEntry, MemorySearchResult
from src.infrastructure.db.postgres_manager import PostgresDatabaseManager
from src.infrastructure.vector_store.helpers import (
    parse_json_metadata,
    serialize_json_metadata,
)


class PgVectorMemoryRepository(BaseMemoryRepository):
    """PostgreSQL + pgvector repository for long-term conversational memories."""

    def __init__(self, db_manager: PostgresDatabaseManager):
        self._db_manager = db_manager

    async def save_memory(
        self,
        entry: MemoryEntry,
        embedding: Sequence[float],
    ) -> MemoryEntry:
        memory_id = entry.id or str(uuid4())
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO memories (id, thread_id, content, importance, metadata, embedding)
                VALUES ($1::uuid, $2, $3, $4, $5::jsonb, $6)
                RETURNING id::text, created_at
                """,
                memory_id,
                entry.thread_id,
                entry.content,
                float(entry.importance),
                serialize_json_metadata(entry.metadata),
                list(embedding),
            )
        return MemoryEntry(
            id=row["id"],
            thread_id=entry.thread_id,
            content=entry.content,
            importance=entry.importance,
            metadata=entry.metadata,
            created_at=row["created_at"],
        )

    async def search_memories(
        self,
        query_embedding: Sequence[float],
        thread_id: str | None = None,
        top_k: int = 5,
    ) -> list[MemorySearchResult]:
        if top_k <= 0:
            return []
        pool = await self._db_manager.get_pool()
        vector_param = list(query_embedding)
        async with pool.acquire() as conn:
            if thread_id:
                rows = await conn.fetch(
                    """
                    SELECT id::text, thread_id, content, importance, metadata, created_at,
                           1 - (embedding <=> $1) AS score
                    FROM memories
                    WHERE thread_id = $2
                    ORDER BY embedding <=> $1 ASC
                    LIMIT $3
                    """,
                    vector_param,
                    thread_id,
                    top_k,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT id::text, thread_id, content, importance, metadata, created_at,
                           1 - (embedding <=> $1) AS score
                    FROM memories
                    ORDER BY embedding <=> $1 ASC
                    LIMIT $2
                    """,
                    vector_param,
                    top_k,
                )

        return [
            MemorySearchResult(
                entry=MemoryEntry(
                    id=row["id"],
                    thread_id=row["thread_id"],
                    content=row["content"],
                    importance=float(row["importance"]),
                    metadata=parse_json_metadata(row["metadata"]),
                    created_at=row["created_at"],
                ),
                score=float(row["score"]),
            )
            for row in rows
        ]

    async def delete_memories_by_thread(self, thread_id: str) -> int:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM memories WHERE thread_id = $1",
                thread_id,
            )
        parts = status.split()
        return int(parts[-1]) if parts and parts[-1].isdigit() else 0
