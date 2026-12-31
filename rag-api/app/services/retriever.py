from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import psycopg
from pgvector.psycopg import Vector
from psycopg.rows import dict_row

from app.config import settings
from app.models.query import Citation, RetrievedChunk
from app.services.embeddings import EmbeddingError, embed_query


def _parse_metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _build_snippet(content: str, max_chars: int = 280) -> str:
    collapsed = " ".join(content.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def retrieve_chunks(
    conn: psycopg.Connection,
    *,
    question: str,
    subject: str | None = None,
    material_ids: list[UUID] | None = None,
    top_k: int | None = None,
    min_similarity: float | None = None,
) -> list[RetrievedChunk]:
    """Embed a question and retrieve top-k matching chunks via pgvector cosine distance."""
    query_vector = embed_query(question)
    if len(query_vector) != settings.embedding_dimensions:
        raise EmbeddingError(
            f"Query embedding dimension mismatch: expected {settings.embedding_dimensions}, "
            f"got {len(query_vector)}."
        )

    limit = top_k if top_k is not None else settings.retrieval_top_k
    threshold = (
        settings.retrieval_min_similarity if min_similarity is None else min_similarity
    )

    vector_param = Vector(query_vector)

    where_clauses = [
        "m.status = 'processed'",
        "dc.embedding IS NOT NULL",
    ]
    params: list[Any] = [vector_param]

    if subject and subject.strip():
        where_clauses.append("LOWER(m.subject) = LOWER(%s)")
        params.append(subject.strip())

    if material_ids:
        where_clauses.append("dc.material_id = ANY(%s::uuid[])")
        params.append([str(mid) for mid in material_ids])

    distance_expr = "dc.embedding <=> %s::vector"
    params.append(vector_param)

    if threshold is not None:
        where_clauses.append(f"(1.0 - ({distance_expr})) >= %s")
        params.append(threshold)

    params.append(limit)

    sql = f"""
        SELECT
            dc.id AS chunk_id,
            dc.material_id,
            m.title,
            m.filename,
            dc.chunk_index,
            dc.content,
            dc.metadata,
            (1.0 - ({distance_expr})) AS similarity
        FROM document_chunks dc
        JOIN materials m ON m.id = dc.material_id
        WHERE {" AND ".join(where_clauses)}
        ORDER BY {distance_expr} ASC, dc.chunk_index ASC
        LIMIT %s;
    """
    # SQL has two distance_expr placeholders after the SELECT/WHERE vector_param.
    # Reuse vector_param explicitly for clarity and zero positional drift.
    ordered_params: list[Any] = [vector_param]
    if subject and subject.strip():
        ordered_params.append(subject.strip())
    if material_ids:
        ordered_params.append([str(mid) for mid in material_ids])
    ordered_params.append(vector_param)
    if threshold is not None:
        ordered_params.append(threshold)
    ordered_params.append(vector_param)
    ordered_params.append(limit)

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, ordered_params)
        rows = cur.fetchall()

    results: list[RetrievedChunk] = []
    for row in rows:
        metadata = _parse_metadata(row.get("metadata"))
        raw_page = metadata.get("page_number")
        page_number = raw_page if isinstance(raw_page, int) else None
        similarity = float(row["similarity"])

        results.append(
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                material_id=row["material_id"],
                title=row["title"],
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                page_number=page_number,
                content=row["content"],
                similarity=similarity,
            )
        )

    return results


def chunks_to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(
            chunk_id=chunk.chunk_id,
            material_id=chunk.material_id,
            title=chunk.title,
            filename=chunk.filename,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            similarity=round(chunk.similarity, 4),
            snippet=_build_snippet(chunk.content),
        )
        for chunk in chunks
    ]