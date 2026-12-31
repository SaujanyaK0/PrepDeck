import json
import logging
import re
from pathlib import Path
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from psycopg.rows import dict_row

from app.config import settings
from app.db import get_db
from app.models.material import (
    MaterialListResponse,
    MaterialRecord,
    MaterialStatus,
    MaterialUploadResponse,
)
from app.services.chunker import chunk_document
from app.services.embeddings import EmbeddingError, embed_chunks
from app.services.parser import (
    DocumentParseError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileError,
    parse_document,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/materials", tags=["materials"])

MATERIAL_COLUMNS = """
    id, filename, title, subject, content_type, file_size_bytes,
    status, chunk_count, error_message, created_at, updated_at
"""

_READ_CHUNK_BYTES = 64 * 1024


def _sanitize_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "untitled").name
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    return cleaned or "untitled"


async def _read_upload_with_limit(file: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0

    while True:
        block = await file.read(_READ_CHUNK_BYTES)
        if not block:
            break
        total += len(block)
        if total > max_bytes:
            raise FileTooLargeError(
                f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB."
            )
        chunks.append(block)

    return b"".join(chunks)


def _row_to_record(row: dict) -> MaterialRecord:
    return MaterialRecord(
        id=row["id"],
        filename=row["filename"],
        title=row["title"],
        subject=row["subject"],
        content_type=row["content_type"],
        file_size_bytes=row["file_size_bytes"],
        status=MaterialStatus(row["status"]),
        chunk_count=row["chunk_count"],
        error_message=row["error_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _mark_failed(conn: psycopg.Connection, material_id: UUID, message: str) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE materials
            SET status = %s,
                error_message = %s,
                updated_at = NOW()
            WHERE id = %s;
            """,
            (MaterialStatus.FAILED.value, message[:1000], material_id),
        )
    conn.commit()


@router.post(
    "",
    response_model=MaterialUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_material(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    subject: str | None = Form(default=None),
    conn: psycopg.Connection = Depends(get_db),
) -> MaterialUploadResponse:
    filename = _sanitize_filename(file.filename)
    resolved_title = (title or Path(filename).stem).strip() or "Untitled Material"
    resolved_subject = subject.strip() if subject and subject.strip() else None

    # Pre-check extension before buffering, then enforce byte limit while streaming.
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}",
        )

    try:
        data = await _read_upload_with_limit(file, settings.max_upload_size_bytes)
    except FileTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc

    # Create the material record in PROCESSING state so failures are traceable.
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            INSERT INTO materials (
                filename, title, subject, content_type, file_size_bytes, status
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING {MATERIAL_COLUMNS};
            """,
            (
                filename,
                resolved_title,
                resolved_subject,
                file.content_type,
                len(data),
                MaterialStatus.PROCESSING.value,
            ),
        )
        material_row = cur.fetchone()
    conn.commit()

    material_id: UUID = material_row["id"]

    try:
        parsed = parse_document(filename=filename, data=data)
        chunks = chunk_document(parsed)
        embed_chunks(chunks)

        with conn.cursor(row_factory=dict_row) as cur:
            chunk_rows = [
                (
                    material_id,
                    chunk.chunk_index,
                    chunk.content,
                    json.dumps(chunk.metadata),
                    chunk.embedding,
                )
                for chunk in chunks
            ]
            cur.executemany(
                """
                INSERT INTO document_chunks (
                    material_id, chunk_index, content, metadata, embedding
                )
                VALUES (%s, %s, %s, %s::jsonb, %s);
                """,
                chunk_rows,
            )

            cur.execute(
                f"""
                UPDATE materials
                SET status = %s,
                    chunk_count = %s,
                    error_message = NULL,
                    updated_at = NOW()
                WHERE id = %s
                RETURNING {MATERIAL_COLUMNS};
                """,
                (MaterialStatus.PROCESSED.value, len(chunks), material_id),
            )
            updated_row = cur.fetchone()
        conn.commit()

        return MaterialUploadResponse(
            material=_row_to_record(updated_row),
            message=f"Processed {len(chunks)} chunk(s) successfully.",
        )

    except UnsupportedFileError as exc:
        logger.warning("Unsupported upload for material %s: %s", material_id, exc)
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileTooLargeError as exc:
        logger.warning("Oversized upload for material %s: %s", material_id, exc)
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)
        ) from exc
    except EmptyDocumentError as exc:
        logger.warning("Empty document for material %s: %s", material_id, exc)
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except DocumentParseError as exc:
        logger.warning("Parse failure for material %s: %s", material_id, exc)
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to parse uploaded document.",
        ) from exc
    except EmbeddingError as exc:
        logger.error("Embedding failure for material %s: %s", material_id, exc)
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider failed while processing material.",
        ) from exc


@router.get("", response_model=MaterialListResponse)
def list_materials(
    subject: str | None = Query(default=None),
    conn: psycopg.Connection = Depends(get_db),
) -> MaterialListResponse:
    with conn.cursor(row_factory=dict_row) as cur:
        if subject and subject.strip():
            cur.execute(
                f"""
                SELECT {MATERIAL_COLUMNS}
                FROM materials
                WHERE LOWER(subject) = LOWER(%s)
                ORDER BY created_at DESC;
                """,
                (subject.strip(),),
            )
        else:
            cur.execute(
                f"""
                SELECT {MATERIAL_COLUMNS}
                FROM materials
                ORDER BY created_at DESC;
                """
            )
        rows = cur.fetchall()

    items = [_row_to_record(row) for row in rows]
    return MaterialListResponse(items=items, total=len(items))


@router.get("/{material_id}", response_model=MaterialRecord)
def get_material(
    material_id: UUID,
    conn: psycopg.Connection = Depends(get_db),
) -> MaterialRecord:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            SELECT {MATERIAL_COLUMNS}
            FROM materials
            WHERE id = %s;
            """,
            (material_id,),
        )
        row = cur.fetchone()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study material not found.",
        )

    return _row_to_record(row)