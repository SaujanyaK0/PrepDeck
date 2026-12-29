import json
from pathlib import Path
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from psycopg.rows import dict_row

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

router = APIRouter(prefix="/materials", tags=["materials"])

MATERIAL_COLUMNS = """
    id, filename, title, subject, content_type, file_size_bytes,
    status, chunk_count, error_message, created_at, updated_at
"""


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
    filename = file.filename or "untitled"
    resolved_title = (title or Path(filename).stem).strip() or "Untitled Material"
    resolved_subject = subject.strip() if subject and subject.strip() else None

    data = await file.read()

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
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileTooLargeError as exc:
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)
        ) from exc
    except EmptyDocumentError as exc:
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except DocumentParseError as exc:
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except EmbeddingError as exc:
        _mark_failed(conn, material_id, str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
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