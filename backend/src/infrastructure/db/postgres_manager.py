import asyncio
import logging
import asyncpg
from pgvector.asyncpg import register_vector

logger = logging.getLogger(__name__)


class PostgresDatabaseManager:
    """Manages asyncpg connection pool and initializes pgvector tables."""

    def __init__(
        self,
        dsn: str,
        embedding_dim: int,
        min_size: int = 1,
        max_size: int = 10,
    ):
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be greater than 0")
        self._dsn = dsn
        self._embedding_dim = int(embedding_dim)
        self._min_size = min_size
        self._max_size = max_size
        self._pool: asyncpg.Pool | None = None
        self._init_lock = asyncio.Lock()
        self._schema_ready = False

    async def _init_connection(self, conn: asyncpg.Connection) -> None:
        await register_vector(conn)

    async def _ensure_extension(self) -> None:
        # Install vector extension before pool init registers the vector type codec.
        conn = await asyncpg.connect(self._dsn)
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        finally:
            await conn.close()

    async def _ensure_schema(self, conn: asyncpg.Connection) -> None:
        dim = self._embedding_dim
        await conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS langgraph_checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                type TEXT NOT NULL,
                checkpoint BYTEA NOT NULL,
                metadata_type TEXT NOT NULL,
                metadata BYTEA NOT NULL,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            );

            CREATE TABLE IF NOT EXISTS langgraph_checkpoint_blobs (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                channel TEXT NOT NULL,
                version TEXT NOT NULL,
                type TEXT NOT NULL,
                blob BYTEA NOT NULL,
                PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
            );

            CREATE TABLE IF NOT EXISTS langgraph_checkpoint_writes (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                channel TEXT NOT NULL,
                type TEXT NOT NULL,
                blob BYTEA NOT NULL,
                task_path TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
            );

            CREATE TABLE IF NOT EXISTS memories (
                id UUID PRIMARY KEY,
                thread_id TEXT NOT NULL,
                content TEXT NOT NULL,
                importance DOUBLE PRECISION NOT NULL DEFAULT 0.5,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding vector({dim}) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_memories_thread_id
                ON memories (thread_id);

            CREATE INDEX IF NOT EXISTS idx_memories_embedding
                ON memories USING hnsw (embedding vector_cosine_ops);

            CREATE TABLE IF NOT EXISTS knowledge_documents (
                id UUID PRIMARY KEY,
                filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id UUID PRIMARY KEY,
                document_id UUID NOT NULL REFERENCES knowledge_documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding vector({dim}) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_document_id
                ON knowledge_chunks (document_id);

            CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_embedding
                ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);

            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL DEFAULT 'local',
                title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                last_mood TEXT NOT NULL DEFAULT 'neutral',
                affection_points INTEGER NOT NULL DEFAULT 50,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_chat_sessions_status_updated
                ON chat_sessions (status, updated_at DESC);

            CREATE TABLE IF NOT EXISTS chat_messages (
                id BIGSERIAL PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                sender_type TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_chat_messages_session_time
                ON chat_messages (session_id, created_at DESC, id DESC);
            """
        )

    async def initialize(self) -> asyncpg.Pool:
        if self._pool is not None and self._schema_ready:
            return self._pool
        async with self._init_lock:
            if self._pool is None:
                await self._ensure_extension()
                self._pool = await asyncpg.create_pool(
                    dsn=self._dsn,
                    min_size=self._min_size,
                    max_size=self._max_size,
                    init=self._init_connection,
                )
            if not self._schema_ready:
                async with self._pool.acquire() as conn:
                    await self._ensure_schema(conn)
                self._schema_ready = True
                logger.info("PostgreSQL + pgvector schema initialized")
            return self._pool

    async def get_pool(self) -> asyncpg.Pool:
        if self._pool is not None and self._schema_ready:
            return self._pool
        return await self.initialize()

    async def close(self) -> None:
        async with self._init_lock:
            if self._pool is not None:
                await self._pool.close()
                self._pool = None
                self._schema_ready = False
