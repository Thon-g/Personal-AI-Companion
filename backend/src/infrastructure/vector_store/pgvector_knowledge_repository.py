from typing import Sequence
from uuid import uuid4

from src.core.interfaces.memory import BaseKnowledgeRepository
from src.domain.models.memory import (
    KnowledgeChunk,
    KnowledgeDocument,
    KnowledgeSearchResult,
)
from src.infrastructure.db.postgres_manager import PostgresDatabaseManager
from src.infrastructure.vector_store.helpers import (
    parse_json_metadata,
    serialize_json_metadata,
)


class PgVectorKnowledgeRepository(BaseKnowledgeRepository):
    """PostgreSQL + pgvector repository for RAG knowledge documents and chunks."""

    def __init__(self, db_manager: PostgresDatabaseManager):
        self._db_manager = db_manager

    async def save_document(
        self,
        document: KnowledgeDocument,
        chunks: Sequence[KnowledgeChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> KnowledgeDocument:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length must match")

        doc_id = document.id or str(uuid4())
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                doc_row = await conn.fetchrow(
                    """
                    INSERT INTO knowledge_documents (id, filename, content_type, chunk_count, metadata)
                    VALUES ($1::uuid, $2, $3, $4, $5::jsonb)
                    RETURNING id::text, created_at
                    """,
                    doc_id,
                    document.filename,
                    document.content_type,
                    len(chunks),
                    serialize_json_metadata(document.metadata),
                )
                if chunks:
                    chunk_rows = [
                        (
                            chunk.id or str(uuid4()),
                            doc_id,
                            chunk.chunk_index,
                            chunk.content,
                            serialize_json_metadata(chunk.metadata),
                            list(vec),
                        )
                        for chunk, vec in zip(chunks, embeddings)
                    ]
                    await conn.executemany(
                        """
                        INSERT INTO knowledge_chunks
                            (id, document_id, chunk_index, content, metadata, embedding)
                        VALUES ($1::uuid, $2::uuid, $3, $4, $5::jsonb, $6)
                        """,
                        chunk_rows,
                    )

        return KnowledgeDocument(
            id=doc_row["id"],
            filename=document.filename,
            content_type=document.content_type,
            chunk_count=len(chunks),
            metadata=document.metadata,
            created_at=doc_row["created_at"],
        )

    async def search_chunks(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[KnowledgeSearchResult]:
        if top_k <= 0:
            return []
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT c.id::text AS chunk_id,
                       c.document_id::text AS document_id,
                       c.chunk_index,
                       c.content,
                       c.metadata,
                       d.filename,
                       1 - (c.embedding <=> $1) AS score
                FROM knowledge_chunks c
                JOIN knowledge_documents d ON d.id = c.document_id
                ORDER BY c.embedding <=> $1 ASC
                LIMIT $2
                """,
                list(query_embedding),
                top_k,
            )

        return [
            KnowledgeSearchResult(
                chunk=KnowledgeChunk(
                    id=row["chunk_id"],
                    document_id=row["document_id"],
                    chunk_index=int(row["chunk_index"]),
                    content=row["content"],
                    metadata=parse_json_metadata(row["metadata"]),
                ),
                filename=row["filename"],
                score=float(row["score"]),
            )
            for row in rows
        ]

    async def list_documents(self) -> list[KnowledgeDocument]:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id::text, filename, content_type, chunk_count, metadata, created_at
                FROM knowledge_documents
                ORDER BY created_at DESC
                """
            )
        return [
            KnowledgeDocument(
                id=row["id"],
                filename=row["filename"],
                content_type=row["content_type"],
                chunk_count=int(row["chunk_count"]),
                metadata=parse_json_metadata(row["metadata"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def delete_document(self, document_id: str) -> bool:
        pool = await self._db_manager.get_pool()
        async with pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM knowledge_documents WHERE id = $1::uuid",
                document_id,
            )
        parts = status.split()
        return int(parts[-1]) > 0 if parts and parts[-1].isdigit() else False
