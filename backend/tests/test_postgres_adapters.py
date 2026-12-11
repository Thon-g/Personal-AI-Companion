import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langgraph.checkpoint.base import WRITES_IDX_MAP
from langgraph.checkpoint.serde.types import ERROR

from src.domain.models.memory import KnowledgeChunk, KnowledgeDocument, MemoryEntry
from src.infrastructure.db.postgres_checkpointer import AsyncpgPostgresCheckpointer
from src.infrastructure.vector_store.pgvector_knowledge_repository import (
    PgVectorKnowledgeRepository,
)
from src.infrastructure.vector_store.pgvector_memory_repository import (
    PgVectorMemoryRepository,
)


class _NullAsyncContext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakePostgresConnection:
    def __init__(self) -> None:
        self.checkpoints: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.blobs: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self.writes: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
        self.memories: list[dict[str, Any]] = []
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []

    def transaction(self):
        return _NullAsyncContext()

    async def execute(self, sql: str, *args: Any) -> str:
        normalized = " ".join(sql.split())
        if normalized.startswith("INSERT INTO langgraph_checkpoints"):
            thread_id, ns, cp_id, parent_id, cp_type, cp_bytes, m_type, m_bytes = args
            self.checkpoints[(thread_id, ns, cp_id)] = {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": cp_id,
                "parent_checkpoint_id": parent_id,
                "type": cp_type,
                "checkpoint": cp_bytes,
                "metadata_type": m_type,
                "metadata": m_bytes,
            }
            return "INSERT 0 1"
        if normalized.startswith("DELETE FROM langgraph_checkpoint_writes"):
            tid = args[0]
            self.writes = {k: v for k, v in self.writes.items() if k[0] != tid}
            return "DELETE 1"
        if normalized.startswith("DELETE FROM langgraph_checkpoint_blobs"):
            tid = args[0]
            self.blobs = {k: v for k, v in self.blobs.items() if k[0] != tid}
            return "DELETE 1"
        if normalized.startswith("DELETE FROM langgraph_checkpoints"):
            tid = args[0]
            self.checkpoints = {k: v for k, v in self.checkpoints.items() if k[0] != tid}
            return "DELETE 1"
        if normalized.startswith("DELETE FROM memories"):
            tid = args[0]
            before = len(self.memories)
            self.memories = [m for m in self.memories if m["thread_id"] != tid]
            return f"DELETE {before - len(self.memories)}"
        if normalized.startswith("DELETE FROM knowledge_documents"):
            doc_id = args[0]
            existed = doc_id in self.documents
            self.documents.pop(doc_id, None)
            self.chunks = [c for c in self.chunks if c["document_id"] != doc_id]
            return f"DELETE {1 if existed else 0}"
        return "OK"

    async def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        normalized = " ".join(sql.split())
        if normalized.startswith("INSERT INTO langgraph_checkpoint_blobs"):
            for tid, ns, ch, ver, b_type, blob in rows:
                self.blobs[(tid, ns, ch, ver)] = {
                    "channel": ch,
                    "version": ver,
                    "type": b_type,
                    "blob": blob,
                }
        elif normalized.startswith("INSERT INTO langgraph_checkpoint_writes"):
            do_update = "DO UPDATE" in normalized
            for tid, ns, cp_id, task_id, idx, ch, w_type, blob, task_path in rows:
                key = (tid, ns, cp_id, task_id, idx)
                if key in self.writes and not do_update:
                    continue
                self.writes[key] = {
                    "task_id": task_id,
                    "idx": idx,
                    "channel": ch,
                    "type": w_type,
                    "blob": blob,
                    "task_path": task_path,
                }
        elif normalized.startswith("INSERT INTO knowledge_chunks"):
            for c_id, doc_id, idx, content, meta_json, vec in rows:
                self.chunks.append(
                    {
                        "chunk_id": c_id,
                        "document_id": doc_id,
                        "chunk_index": idx,
                        "content": content,
                        "metadata": meta_json,
                        "embedding": list(vec),
                    }
                )

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(sql.split())
        if "FROM langgraph_checkpoints" in normalized:
            tid, ns = args[0], args[1]
            if "AND checkpoint_id = $3" in normalized:
                return self.checkpoints.get((tid, ns, args[2]))
            candidates = [
                row
                for (r_tid, r_ns, _), row in self.checkpoints.items()
                if r_tid == tid and r_ns == ns
            ]
            if not candidates:
                return None
            return sorted(candidates, key=lambda r: r["checkpoint_id"], reverse=True)[0]
        if normalized.startswith("INSERT INTO memories"):
            m_id, tid, content, importance, meta_json, vec = args
            now = datetime.now(timezone.utc)
            self.memories.append(
                {
                    "id": m_id,
                    "thread_id": tid,
                    "content": content,
                    "importance": importance,
                    "metadata": meta_json,
                    "embedding": list(vec),
                    "created_at": now,
                }
            )
            return {"id": m_id, "created_at": now}
        if normalized.startswith("INSERT INTO knowledge_documents"):
            doc_id, filename, ctype, count, meta_json = args
            now = datetime.now(timezone.utc)
            self.documents[doc_id] = {
                "id": doc_id,
                "filename": filename,
                "content_type": ctype,
                "chunk_count": count,
                "metadata": meta_json,
                "created_at": now,
            }
            return {"id": doc_id, "created_at": now}
        return None

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(sql.split())
        if "FROM langgraph_checkpoint_blobs" in normalized:
            tid, ns, channels = args
            return [
                row
                for (r_tid, r_ns, ch, _), row in self.blobs.items()
                if r_tid == tid and r_ns == ns and ch in channels
            ]
        if "FROM langgraph_checkpoint_writes" in normalized:
            tid, ns, cp_id = args
            rows = [
                row
                for (r_tid, r_ns, r_cp, _, _), row in self.writes.items()
                if r_tid == tid and r_ns == ns and r_cp == cp_id
            ]
            return sorted(rows, key=lambda r: (r["task_path"], r["task_id"], r["idx"]))
        if "FROM langgraph_checkpoints" in normalized:
            rows = list(self.checkpoints.values())
            if args:
                tid = args[0]
                rows = [r for r in rows if r["thread_id"] == tid]
            return sorted(rows, key=lambda r: r["checkpoint_id"], reverse=True)
        if "FROM memories" in normalized:
            rows = list(self.memories)
            if "WHERE thread_id = $2" in normalized:
                rows = [m for m in rows if m["thread_id"] == args[1]]
            top_k = args[-1]
            return [{**m, "score": 0.91} for m in rows[:top_k]]
        if "FROM knowledge_chunks c" in normalized:
            top_k = args[1]
            return [
                {
                    "chunk_id": c["chunk_id"],
                    "document_id": c["document_id"],
                    "chunk_index": c["chunk_index"],
                    "content": c["content"],
                    "metadata": c["metadata"],
                    "filename": self.documents[c["document_id"]]["filename"],
                    "score": 0.89,
                }
                for c in self.chunks[:top_k]
                if c["document_id"] in self.documents
            ]
        if "FROM knowledge_documents" in normalized:
            return sorted(
                self.documents.values(),
                key=lambda d: d["created_at"],
                reverse=True,
            )
        return []


class FakePoolAcquire:
    def __init__(self, conn: FakePostgresConnection):
        self._conn = conn

    async def __aenter__(self) -> FakePostgresConnection:
        return self._conn

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakePool:
    def __init__(self, conn: FakePostgresConnection):
        self._conn = conn

    def acquire(self) -> FakePoolAcquire:
        return FakePoolAcquire(self._conn)


class FakeDatabaseManager:
    def __init__(self) -> None:
        self.conn = FakePostgresConnection()
        self.pool = FakePool(self.conn)

    async def get_pool(self):
        return self.pool


class TestPostgresAdapters(unittest.IsolatedAsyncioTestCase):
    async def test_asyncpg_checkpointer_put_get_writes_list_and_delete(self):
        db = FakeDatabaseManager()
        saver = AsyncpgPostgresCheckpointer(db_manager=db)  # type: ignore[arg-type]

        v1 = saver.get_next_version(None, None)
        self.assertTrue(v1.startswith("00000000000000000000000000000001."))

        cfg = {"configurable": {"thread_id": "t-pg", "checkpoint_ns": ""}}
        cp1 = {
            "v": 2,
            "id": "0001",
            "ts": "2026-12-07T00:00:00Z",
            "channel_values": {"messages": ["hello"], "affection_points": 55},
            "channel_versions": {"messages": v1, "affection_points": v1},
            "versions_seen": {},
            "pending_sends": [],
            "updated_channels": ["messages"],
        }
        saved_cfg = await saver.aput(
            cfg,
            cp1,  # type: ignore[arg-type]
            {"source": "loop", "step": 1},
            {"messages": v1, "affection_points": v1},
        )
        await saver.aput_writes(saved_cfg, [("messages", "delta")], task_id="task-1")
        await saver.aput_writes(saved_cfg, [(ERROR, "warn")], task_id="task-2")

        tup = await saver.aget_tuple(cfg)
        self.assertIsNotNone(tup)
        assert tup is not None
        self.assertEqual(tup.checkpoint["channel_values"]["affection_points"], 55)
        self.assertEqual(tup.metadata["step"], 1)
        self.assertEqual(len(tup.pending_writes or []), 2)
        self.assertEqual(
            db.conn.writes[("t-pg", "", "0001", "task-2", WRITES_IDX_MAP[ERROR])]["channel"],
            ERROR,
        )

        listed = [item async for item in saver.alist(cfg, filter={"step": 1}, limit=5)]
        self.assertEqual(len(listed), 1)

        await saver.adelete_thread("t-pg")
        self.assertIsNone(await saver.aget_tuple(cfg))

    async def test_pgvector_memory_repository_crud(self):
        db = FakeDatabaseManager()
        repo = PgVectorMemoryRepository(db_manager=db)  # type: ignore[arg-type]

        saved = await repo.save_memory(
            MemoryEntry(
                thread_id="t-mem",
                content="User loves robotics",
                importance=0.8,
                metadata={"source": "summarize"},
            ),
            embedding=[0.1, 0.2, 0.3],
        )
        self.assertIsNotNone(saved.id)

        results = await repo.search_memories([0.1, 0.2, 0.3], thread_id="t-mem", top_k=3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].entry.content, "User loves robotics")
        self.assertEqual(results[0].entry.metadata, {"source": "summarize"})

        deleted = await repo.delete_memories_by_thread("t-mem")
        self.assertEqual(deleted, 1)

    async def test_pgvector_knowledge_repository_crud(self):
        db = FakeDatabaseManager()
        repo = PgVectorKnowledgeRepository(db_manager=db)  # type: ignore[arg-type]
        doc_id = str(uuid4())

        doc = await repo.save_document(
            document=KnowledgeDocument(
                id=doc_id,
                filename="lore.md",
                content_type="text/markdown",
                chunk_count=1,
            ),
            chunks=[
                KnowledgeChunk(
                    document_id=doc_id,
                    chunk_index=0,
                    content="Sora la mot tro ly ca nhan AI song tai Tokyo ao.",
                    metadata={"filename": "lore.md"},
                )
            ],
            embeddings=[[0.2, 0.4, 0.6]],
        )
        self.assertEqual(doc.filename, "lore.md")

        hits = await repo.search_chunks([0.2, 0.4, 0.6], top_k=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].filename, "lore.md")
        self.assertIn("Sora", hits[0].chunk.content)

        docs = await repo.list_documents()
        self.assertEqual(len(docs), 1)

        self.assertTrue(await repo.delete_document(doc_id))
        self.assertFalse(await repo.delete_document(doc_id))


if __name__ == "__main__":
    unittest.main()
