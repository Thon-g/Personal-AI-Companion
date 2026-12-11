from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class MemoryEntry(BaseModel):
    id: str | None = None
    thread_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class MemorySearchResult(BaseModel):
    entry: MemoryEntry
    score: float


class KnowledgeDocument(BaseModel):
    id: str
    filename: str = Field(..., min_length=1)
    content_type: str
    chunk_count: int = Field(..., ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class KnowledgeChunk(BaseModel):
    id: str | None = None
    document_id: str
    chunk_index: int = Field(..., ge=0)
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeSearchResult(BaseModel):
    chunk: KnowledgeChunk
    filename: str
    score: float
