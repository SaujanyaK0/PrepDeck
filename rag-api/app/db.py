from collections.abc import Generator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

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

# Idempotent column additions for databases created before these fields existed.
MIGRATION_SQL = """
ALTER TABLE materials ADD COLUMN IF NOT EXISTS embedding_provider TEXT;
ALTER TABLE materials ADD COLUMN IF NOT EXISTS embedding_model TEXT;
ALTER TABLE materials ADD COLUMN IF NOT EXISTS embedding_dimensions INTEGER;
ALTER TABLE materials ADD COLUMN IF NOT EXISTS user_id TEXT;
CREATE INDEX IF NOT EXISTS idx_materials_user_id_created_at
    ON materials (user_id, created_at DESC);
"""

_POOL_MIN_SIZE = 1
_POOL_MAX_SIZE = 10
_POOL_OPEN_TIMEOUT_SECONDS = 10.0

_pool: ConnectionPool | None = None


def _configure_connection(conn: psycopg.Connection) -> None:
    register_vector(conn)
    # register_vector runs a query; the pool requires an idle connection.
    conn.commit()


@contextmanager
def db_connection() -> Generator[psycopg.Connection, None, None]:
    """Borrow a pooled connection; commit on success, roll back on error."""
    if _pool is None:
        raise RuntimeError("Database pool is not initialized. Call init_db() first.")

    with _pool.connection() as conn:
        yield conn


def get_db() -> Generator[psycopg.Connection, None, None]:
    """FastAPI dependency that yields a transactional psycopg connection."""
    with db_connection() as conn:
        yield conn


def init_db() -> None:
    """Open the connection pool and create extensions, tables, columns, and indexes."""
    global _pool

    # Ensure pgvector exists before registering the vector adapter on a fresh DB.
    with psycopg.connect(settings.database_url, autocommit=True) as bootstrap_conn:
        bootstrap_conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    if _pool is None:
        pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=_POOL_MIN_SIZE,
            max_size=_POOL_MAX_SIZE,
            configure=_configure_connection,
            check=ConnectionPool.check_connection,
            open=False,
        )
        try:
            pool.open(wait=True, timeout=_POOL_OPEN_TIMEOUT_SECONDS)
        except Exception:
            pool.close()
            raise
        _pool = pool

    try:
        with db_connection() as conn:
            conn.execute(SCHEMA_SQL)
            conn.execute(MIGRATION_SQL)
    except Exception:
        close_db()
        raise


def close_db() -> None:
    """Close the connection pool if it is open."""
    global _pool

    if _pool is not None:
        _pool.close()
        _pool = None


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