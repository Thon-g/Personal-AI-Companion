from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class KnowledgeDocumentResponse(BaseModel):
    id: str
    filename: str
    content_type: str
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class KnowledgeSearchResultResponse(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: float


class KnowledgeDeleteResponse(BaseModel):
    deleted: bool
    document_id: str
