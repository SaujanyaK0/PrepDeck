from __future__ import annotations

import logging

import psycopg
from fastapi import APIRouter, Depends, HTTPException, status

from app.db import get_db
from app.deps import get_current_user_id
from app.models.query import Citation, QueryRequest, QueryResponse
from app.services.embeddings import EmbeddingError
from app.services.generator import GenerationError, generate_answer
from app.services.retriever import chunks_to_citations, retrieve_chunks

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])


@router.post("/search", response_model=list[Citation])
def search_chunks(
    payload: QueryRequest,
    user_id: str = Depends(get_current_user_id),
    conn: psycopg.Connection = Depends(get_db),
) -> list[Citation]:
    try:
        chunks = retrieve_chunks(
            conn,
            user_id=user_id,
            question=payload.question,
            subject=payload.subject,
            material_ids=payload.material_ids,
            top_k=payload.top_k,
        )
    except EmbeddingError as exc:
        logger.error("Query embedding failed during /search: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider failed while searching materials.",
        ) from exc

    return chunks_to_citations(chunks)


@router.post("/query", response_model=QueryResponse)
def query_materials(
    payload: QueryRequest,
    user_id: str = Depends(get_current_user_id),
    conn: psycopg.Connection = Depends(get_db),
) -> QueryResponse:
    try:
        chunks = retrieve_chunks(
            conn,
            user_id=user_id,
            question=payload.question,
            subject=payload.subject,
            material_ids=payload.material_ids,
            top_k=payload.top_k,
        )
    except EmbeddingError as exc:
        logger.error("Query embedding failed during /query: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider failed while searching materials.",
        ) from exc

    citations = chunks_to_citations(chunks)

    try:
        answer, provider, model = generate_answer(
            question=payload.question,
            chunks=chunks,
        )
    except GenerationError as exc:
        logger.error("Answer generation failed during /query: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider failed while synthesizing answer.",
        ) from exc

    return QueryResponse(
        answer=answer,
        citations=citations,
        provider=provider,
        model=model,
        chunks_retrieved=len(chunks),
    )