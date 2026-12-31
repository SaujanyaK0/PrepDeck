import json
import logging
import re
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from psycopg.rows import dict_row

from app.config import settings
from app.db import get_db
from app.deps import get_current_user_id
from app.models.material import (
    MaterialDeleteResponse,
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
    status, chunk_count, error_message,
    embedding_provider, embedding_model, embedding_dimensions,
    created_at, updated_at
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
        embedding_provider=row["embedding_provider"],
        embedding_model=row["embedding_model"],
        embedding_dimensions=row["embedding_dimensions"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _not_found() -> HTTPException:
    # Also used for other users' materials, so their existence is not revealed.
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Study material not found.",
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
            WHERE id = %s AND status = %s;
            """,
            (
                MaterialStatus.FAILED.value,
                message[:1000],
                material_id,
                MaterialStatus.PROCESSING.value,
            ),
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
    user_id: str = Depends(get_current_user_id),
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
                filename, title, subject, content_type, file_size_bytes, status,
                embedding_provider, embedding_model, embedding_dimensions, user_id
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING {MATERIAL_COLUMNS};
            """,
            (
                filename,
                resolved_title,
                resolved_subject,
                file.content_type,
                len(data),
                MaterialStatus.PROCESSING.value,
                settings.embedding_provider,
                settings.embedding_model,
                settings.embedding_dimensions,
                user_id,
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
                WHERE id = %s AND status = %s
                RETURNING {MATERIAL_COLUMNS};
                """,
                (
                    MaterialStatus.PROCESSED.value,
                    len(chunks),
                    material_id,
                    MaterialStatus.PROCESSING.value,
                ),
            )
            updated_row = cur.fetchone()

        if updated_row is None:
            # A stale reset ran while this upload was working: discard the chunks.
            conn.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Material is no longer processing; upload results were discarded.",
            )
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
    material_status: MaterialStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user_id: str = Depends(get_current_user_id),
    conn: psycopg.Connection = Depends(get_db),
) -> MaterialListResponse:
    where_clauses = ["user_id = %(user_id)s"]
    params: dict[str, Any] = {"user_id": user_id}

    if subject and subject.strip():
        where_clauses.append("LOWER(subject) = LOWER(%(subject)s)")
        params["subject"] = subject.strip()

    if material_status is not None:
        where_clauses.append("status = %(status)s")
        params["status"] = material_status.value

    where_sql = f"WHERE {' AND '.join(where_clauses)}"

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"SELECT COUNT(*) AS total FROM materials {where_sql};",
            params,
        )
        total = cur.fetchone()["total"]

        cur.execute(
            f"""
            SELECT {MATERIAL_COLUMNS}
            FROM materials
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT %(limit)s OFFSET %(offset)s;
            """,
            {**params, "limit": limit, "offset": offset},
        )
        rows = cur.fetchall()

    items = [_row_to_record(row) for row in rows]
    return MaterialListResponse(items=items, total=total)


@router.get("/{material_id}", response_model=MaterialRecord)
def get_material(
    material_id: UUID,
    user_id: str = Depends(get_current_user_id),
    conn: psycopg.Connection = Depends(get_db),
) -> MaterialRecord:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            SELECT {MATERIAL_COLUMNS}
            FROM materials
            WHERE id = %s AND user_id = %s;
            """,
            (material_id, user_id),
        )
        row = cur.fetchone()

    if not row:
        raise _not_found()

    return _row_to_record(row)


@router.post("/{material_id}/stale-reset", response_model=MaterialRecord)
def reset_stale_material(
    material_id: UUID,
    user_id: str = Depends(get_current_user_id),
    conn: psycopg.Connection = Depends(get_db),
) -> MaterialRecord:
    ttl_minutes = settings.processing_stale_ttl_minutes
    error_message = (
        f"Processing did not finish within {ttl_minutes} minute(s); "
        "marked as failed by stale reset."
    )

    with conn.cursor(row_factory=dict_row) as cur:
        # A single conditional UPDATE keeps the check and transition atomic.
        cur.execute(
            f"""
            UPDATE materials
            SET status = %s,
                error_message = %s,
                updated_at = NOW()
            WHERE id = %s
              AND user_id = %s
              AND status = %s
              AND updated_at < NOW() - make_interval(mins => %s::int)
            RETURNING {MATERIAL_COLUMNS};
            """,
            (
                MaterialStatus.FAILED.value,
                error_message,
                material_id,
                user_id,
                MaterialStatus.PROCESSING.value,
                ttl_minutes,
            ),
        )
        row = cur.fetchone()

        if row is None:
            cur.execute(
                "SELECT status FROM materials WHERE id = %s AND user_id = %s;",
                (material_id, user_id),
            )
            current = cur.fetchone()
            if current is None:
                raise _not_found()
            if current["status"] == MaterialStatus.PROCESSING.value:
                detail = (
                    f"Material is still fresh; it can be reset after {ttl_minutes} minute(s)."
                )
            else:
                detail = f"Material is not processing (status: {current['status']})."
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)

    conn.commit()
    logger.warning("Reset stale material %s to failed.", material_id)
    return _row_to_record(row)


@router.delete("/{material_id}", response_model=MaterialDeleteResponse)
def delete_material(
    material_id: UUID,
    user_id: str = Depends(get_current_user_id),
    conn: psycopg.Connection = Depends(get_db),
) -> MaterialDeleteResponse:
    with conn.cursor() as cur:
        # Check ownership and lock the row before touching its chunks.
        cur.execute(
            "SELECT id FROM materials WHERE id = %s AND user_id = %s FOR UPDATE;",
            (material_id, user_id),
        )
        if cur.fetchone() is None:
            raise _not_found()

        cur.execute(
            "DELETE FROM document_chunks WHERE material_id = %s;",
            (material_id,),
        )
        deleted_chunks = cur.rowcount

        cur.execute("DELETE FROM materials WHERE id = %s;", (material_id,))

    # Commit before responding so success is only reported once the delete is saved.
    conn.commit()
    logger.info("Deleted material %s with %d chunk(s).", material_id, deleted_chunks)

    return MaterialDeleteResponse(
        id=material_id,
        deleted_chunks=deleted_chunks,
        message="Study material deleted.",
    )