from collections.abc import AsyncIterator, Sequence
import random
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    get_checkpoint_id,
    get_serializable_checkpoint_metadata,
)
from langgraph.checkpoint.memory import InMemorySaver

from src.core.interfaces.memory import BaseCheckpointerProvider
from src.infrastructure.db.postgres_manager import PostgresDatabaseManager


class AsyncpgPostgresCheckpointer(BaseCheckpointSaver[str]):
    """Async LangGraph checkpoint saver backed by PostgreSQL via asyncpg."""

    def __init__(
        self,
        db_manager: PostgresDatabaseManager,
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self._db_manager = db_manager

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    async def _load_channel_values(
        self,
        conn: Any,
        thread_id: str,
        checkpoint_ns: str,
        channel_versions: ChannelVersions,
    ) -> dict[str, Any]:
        if not channel_versions:
            return {}
        rows = await conn.fetch(
            """
            SELECT channel, version, type, blob
            FROM langgraph_checkpoint_blobs
            WHERE thread_id = $1 AND checkpoint_ns = $2 AND channel = ANY($3::text[])
            """,
            thread_id,
            checkpoint_ns,
            list(channel_versions.keys()),
        )
        values: dict[str, Any] = {}
        for row in rows:
            channel = row["channel"]
            expected_ver = str(channel_versions.get(channel, ""))
            if row["version"] != expected_ver or row["type"] == "empty":
                continue
            values[channel] = self.serde.loads_typed((row["type"], bytes(row["blob"])))
        return values

    async def _load_pending_writes(
        self,
        conn: Any,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        rows = await conn.fetch(
            """
            SELECT task_id, channel, type, blob
            FROM langgraph_checkpoint_writes
            WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3
            ORDER BY task_path ASC, task_id ASC, idx ASC
            """,
            thread_id,
            checkpoint_ns,
            checkpoint_id,
        )
        return [
            (
                row["task_id"],
                row["channel"],
                self.serde.loads_typed((row["type"], bytes(row["blob"]))),
            )
            for row in rows
        ]

    async def _hydrate_tuple(
        self,
        conn: Any,
        row: Any,
    ) -> CheckpointTuple:
        thread_id = row["thread_id"]
        checkpoint_ns = row["checkpoint_ns"]
        checkpoint_id = row["checkpoint_id"]
        parent_id = row["parent_checkpoint_id"]

        checkpoint_data: Checkpoint = self.serde.loads_typed(
            (row["type"], bytes(row["checkpoint"]))
        )
        channel_values = await self._load_channel_values(
            conn,
            thread_id,
            checkpoint_ns,
            checkpoint_data.get("channel_versions", {}),
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (row["metadata_type"], bytes(row["metadata"]))
        )
        pending_writes = await self._load_pending_writes(
            conn, thread_id, checkpoint_ns, checkpoint_id
        )

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint={**checkpoint_data, "channel_values": channel_values},
            metadata=metadata,
            pending_writes=pending_writes,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
        )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            if checkpoint_id:
                row = await conn.fetchrow(
                    """
                    SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                           type, checkpoint, metadata_type, metadata
                    FROM langgraph_checkpoints
                    WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3
                    """,
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                )
            else:
                row = await conn.fetchrow(
                    """
                    SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                           type, checkpoint, metadata_type, metadata
                    FROM langgraph_checkpoints
                    WHERE thread_id = $1 AND checkpoint_ns = $2
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    thread_id,
                    checkpoint_ns,
                )
            if row is None:
                return None
            return await self._hydrate_tuple(conn, row)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        clauses: list[str] = []
        params: list[Any] = []

        if config is not None:
            configurable = config.get("configurable", {})
            if "thread_id" in configurable:
                params.append(configurable["thread_id"])
                clauses.append(f"thread_id = ${len(params)}")
            if "checkpoint_ns" in configurable:
                params.append(configurable["checkpoint_ns"])
                clauses.append(f"checkpoint_ns = ${len(params)}")
            if cp_id := get_checkpoint_id(config):
                params.append(cp_id)
                clauses.append(f"checkpoint_id = ${len(params)}")

        if before is not None and (before_id := get_checkpoint_id(before)):
            params.append(before_id)
            clauses.append(f"checkpoint_id < ${len(params)}")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                   type, checkpoint, metadata_type, metadata
            FROM langgraph_checkpoints
            {where_sql}
            ORDER BY checkpoint_id DESC
        """

        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            yielded = 0
            for row in rows:
                if limit is not None and yielded >= limit:
                    break
                item = await self._hydrate_tuple(conn, row)
                if filter and not all(
                    val == item.metadata.get(key) for key, val in filter.items()
                ):
                    continue
                yielded += 1
                yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]

        cp_type, cp_bytes = self.serde.dumps_typed(c)
        clean_meta = get_serializable_checkpoint_metadata(config, metadata)
        meta_type, meta_bytes = self.serde.dumps_typed(clean_meta)

        blob_records = []
        for channel, version in new_versions.items():
            if channel in values:
                b_type, b_bytes = self.serde.dumps_typed(values[channel])
            else:
                b_type, b_bytes = ("empty", b"")
            blob_records.append(
                (thread_id, checkpoint_ns, channel, str(version), b_type, b_bytes)
            )

        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                if blob_records:
                    await conn.executemany(
                        """
                        INSERT INTO langgraph_checkpoint_blobs
                            (thread_id, checkpoint_ns, channel, version, type, blob)
                        VALUES ($1, $2, $3, $4, $5, $6)
                        ON CONFLICT (thread_id, checkpoint_ns, channel, version)
                        DO UPDATE SET type = EXCLUDED.type, blob = EXCLUDED.blob
                        """,
                        blob_records,
                    )
                await conn.execute(
                    """
                    INSERT INTO langgraph_checkpoints
                        (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                         type, checkpoint, metadata_type, metadata)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id)
                    DO UPDATE SET
                        parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
                        type = EXCLUDED.type,
                        checkpoint = EXCLUDED.checkpoint,
                        metadata_type = EXCLUDED.metadata_type,
                        metadata = EXCLUDED.metadata
                    """,
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_checkpoint_id,
                    cp_type,
                    cp_bytes,
                    meta_type,
                    meta_bytes,
                )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        regular_rows = []
        special_rows = []
        for idx, (channel, value) in enumerate(writes):
            mapped_idx = WRITES_IDX_MAP.get(channel, idx)
            w_type, w_bytes = self.serde.dumps_typed(value)
            row = (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                task_id,
                mapped_idx,
                channel,
                w_type,
                w_bytes,
                task_path,
            )
            if mapped_idx >= 0:
                regular_rows.append(row)
            else:
                special_rows.append(row)

        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                if regular_rows:
                    await conn.executemany(
                        """
                        INSERT INTO langgraph_checkpoint_writes
                            (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                             channel, type, blob, task_path)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                        ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                        DO NOTHING
                        """,
                        regular_rows,
                    )
                if special_rows:
                    await conn.executemany(
                        """
                        INSERT INTO langgraph_checkpoint_writes
                            (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                             channel, type, blob, task_path)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                        ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                        DO UPDATE SET
                            channel = EXCLUDED.channel,
                            type = EXCLUDED.type,
                            blob = EXCLUDED.blob,
                            task_path = EXCLUDED.task_path
                        """,
                        special_rows,
                    )

    async def adelete_thread(self, thread_id: str) -> None:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "DELETE FROM langgraph_checkpoint_writes WHERE thread_id = $1",
                    thread_id,
                )
                await conn.execute(
                    "DELETE FROM langgraph_checkpoint_blobs WHERE thread_id = $1",
                    thread_id,
                )
                await conn.execute(
                    "DELETE FROM langgraph_checkpoints WHERE thread_id = $1",
                    thread_id,
                )


class PostgresCheckpointerProvider(BaseCheckpointerProvider):
    """Provides a PostgreSQL-backed LangGraph checkpointer."""

    def __init__(self, db_manager: PostgresDatabaseManager):
        self._db_manager = db_manager
        self._saver = AsyncpgPostgresCheckpointer(db_manager=db_manager)

    async def setup(self) -> None:
        await self._db_manager.initialize()

    def get_saver(self) -> AsyncpgPostgresCheckpointer:
        return self._saver

    async def close(self) -> None:
        await self._db_manager.close()


class InMemoryCheckpointerProvider(BaseCheckpointerProvider):
    """Provides an in-memory LangGraph checkpointer for local/offline runs."""

    def __init__(self) -> None:
        self._saver = InMemorySaver()

    async def setup(self) -> None:
        return None

    def get_saver(self) -> InMemorySaver:
        return self._saver

    async def close(self) -> None:
        return None
