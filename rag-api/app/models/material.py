from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class MaterialStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


class MaterialUploadMetadata(BaseModel):
    title: str | None = Field(default=None, max_length=255)
    subject: str | None = Field(default=None, max_length=120)


class DocumentChunk(BaseModel):
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None


class MaterialRecord(BaseModel):
    id: UUID
    filename: str
    title: str
    subject: str | None = None
    content_type: str | None = None
    file_size_bytes: int = Field(ge=0)
    status: MaterialStatus
    chunk_count: int = Field(default=0, ge=0)
    error_message: str | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    created_at: datetime
    updated_at: datetime


class MaterialUploadResponse(BaseModel):
    material: MaterialRecord
    message: str = "Study material uploaded and processed."


class MaterialListResponse(BaseModel):
    items: list[MaterialRecord]
    total: int = Field(ge=0)


class MaterialDeleteResponse(BaseModel):
    id: UUID
    deleted_chunks: int = Field(ge=0)
    message: str