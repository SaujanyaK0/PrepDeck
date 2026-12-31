from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    subject: str | None = Field(default=None, max_length=120)
    material_ids: list[UUID] | None = Field(default=None, max_length=50)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Citation(BaseModel):
    chunk_id: UUID
    material_id: UUID
    title: str
    filename: str
    chunk_index: int = Field(ge=0)
    page_number: int | None = None
    similarity: float = Field(ge=-1.0, le=1.0)
    snippet: str


class RetrievedChunk(BaseModel):
    chunk_id: UUID
    material_id: UUID
    title: str
    filename: str
    chunk_index: int = Field(ge=0)
    page_number: int | None = None
    content: str
    similarity: float


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    provider: str
    model: str
    chunks_retrieved: int = Field(ge=0)