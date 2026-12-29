from collections.abc import Generator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings


SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS materials (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename TEXT NOT NULL,
    title TEXT NOT NULL,
    subject TEXT,
    content_type TEXT,
    file_size_bytes BIGINT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'uploaded',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    material_id UUID NOT NULL REFERENCES materials(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    embedding VECTOR({settings.embedding_dimensions}),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (material_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_material_id
    ON document_chunks (material_id);
"""


def _configure_connection(conn: psycopg.Connection) -> None:
    conn.autocommit = False
    register_vector(conn)


@contextmanager
def db_connection() -> Generator[psycopg.Connection, None, None]:
    conn = psycopg.connect(settings.database_url)
    try:
        _configure_connection(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()



def get_db() -> Generator[psycopg.Connection, None, None]:
    """FastAPI dependency that yields a transactional psycopg connection."""
    with db_connection() as conn:
        yield conn


def init_db() -> None:
    """Create required extensions, tables, and indexes."""
    # Ensure pgvector exists before registering the vector adapter on a fresh DB.
    with psycopg.connect(settings.database_url, autocommit=True) as bootstrap_conn:
        bootstrap_conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    with db_connection() as conn:
        conn.execute(SCHEMA_SQL)


def ping_db() -> bool:
    """Verify database connectivity."""
    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.fetchone()
        return True
    except psycopg.Error:
        return False