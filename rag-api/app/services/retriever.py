from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import psycopg
from pgvector import Vector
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


def _coerce_page_number(raw: Any) -> int | None:
    """Return a one-based page number from an int or integer string, else None."""
    # bool is a subclass of int, so it must be rejected first.
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        return None
    try:
        page_number = int(raw)
    except ValueError:
        return None
    return page_number if page_number >= 1 else None


def _build_snippet(content: str, max_chars: int = 280) -> str:
    collapsed = " ".join(content.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _build_search_query(
    *,
    user_id: str,
    query_vector: list[float],
    subject: str | None,
    material_ids: list[UUID] | None,
    limit: int,
    min_similarity: float | None,
) -> tuple[str, dict[str, Any]]:
    """Build the similarity search SQL and its named parameters together."""
    params: dict[str, Any] = {
        "user_id": user_id,
        "query_vector": Vector(query_vector),
        "limit": limit,
    }
    distance_expr = "dc.embedding <=> %(query_vector)s::vector"
    where_clauses = [
        "m.user_id = %(user_id)s",
        "m.status = 'processed'",
        "dc.embedding IS NOT NULL",
    ]

    if subject and subject.strip():
        where_clauses.append("LOWER(m.subject) = LOWER(%(subject)s)")
        params["subject"] = subject.strip()

    if material_ids:
        where_clauses.append("dc.material_id = ANY(%(material_ids)s::uuid[])")
        params["material_ids"] = material_ids

    if min_similarity is not None:
        where_clauses.append(f"(1.0 - ({distance_expr})) >= %(min_similarity)s")
        params["min_similarity"] = min_similarity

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
        ORDER BY {distance_expr} ASC
        LIMIT %(limit)s;
    """
    return sql, params


def retrieve_chunks(
    conn: psycopg.Connection,
    *,
    user_id: str,
    question: str,
    subject: str | None = None,
    material_ids: list[UUID] | None = None,
    top_k: int | None = None,
    min_similarity: float | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the user's top-k chunks for a question by pgvector cosine distance."""
    limit = top_k if top_k is not None else settings.retrieval_top_k
    if limit < 1:
        raise ValueError("top_k must be at least 1.")

    query_vector = embed_query(question)
    if len(query_vector) != settings.embedding_dimensions:
        raise EmbeddingError(
            f"Query embedding dimension mismatch: expected {settings.embedding_dimensions}, "
            f"got {len(query_vector)}."
        )

    sql, params = _build_search_query(
        user_id=user_id,
        query_vector=query_vector,
        subject=subject,
        material_ids=material_ids,
        limit=limit,
        min_similarity=(
            settings.retrieval_min_similarity
            if min_similarity is None
            else min_similarity
        ),
    )

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    results: list[RetrievedChunk] = []
    for row in rows:
        metadata = _parse_metadata(row.get("metadata"))

        results.append(
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                material_id=row["material_id"],
                title=row["title"],
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                page_number=_coerce_page_number(metadata.get("page_number")),
                content=row["content"],
                similarity=float(row["similarity"]),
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