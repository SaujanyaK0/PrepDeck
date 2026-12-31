import os
import sys
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Set before importing the app: settings load at import time, and these
# take precedence over any local .env file.
os.environ.update(
    {
        "APP_ENV": "development",
        "EMBEDDING_PROVIDER": "gemini",
        "EMBEDDING_DIMENSIONS": "768",
        "GEMINI_API_KEY": "",
        "MAX_UPLOAD_SIZE_MB": "1",
        "ALLOWED_EXTENSIONS": ".pdf,.txt,.md",
        "CHUNK_SIZE": "800",
        "CHUNK_OVERLAP": "150",
        "RETRIEVAL_TOP_K": "5",
        "RETRIEVAL_MIN_SIMILARITY": "",
    }
)

import pytest
from fastapi.testclient import TestClient

from app.db import get_db
from app.main import app


class FakeCursor:
    """Understands only the SQL statements exercised by these tests."""

    def __init__(self, conn: "FakeConnection") -> None:
        self.conn = conn
        self.rows: list[dict] = []
        self.rowcount = -1

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def fetchone(self) -> dict | None:
        return self.rows[0] if self.rows else None

    def fetchall(self) -> list[dict]:
        return self.rows

    def execute(self, sql: str, params=None) -> None:
        sql = " ".join(sql.split())
        materials = self.conn.working["materials"]
        self.rows = []

        if sql.startswith("INSERT INTO materials"):
            row = self.conn.new_material(*params)
            materials[row["id"]] = row
            self.rows = [dict(row)]
        elif sql.startswith("UPDATE materials SET status = %s, error_message = %s"):
            new_status, message, material_id, expected_status = params
            row = materials.get(material_id)
            self.rowcount = 0
            if row and row["status"] == expected_status:
                row.update(status=new_status, error_message=message)
                self.rowcount = 1
        elif sql.startswith("SELECT COUNT(*) AS total FROM materials"):
            self.rows = [{"total": len(self._filter(sql, params))}]
        elif sql.startswith("SELECT id FROM materials WHERE id = %s AND user_id = %s"):
            row = self._owned(*params)
            self.rows = [{"id": row["id"]}] if row else []
        elif sql.startswith("SELECT id, filename") and "WHERE id = %s AND user_id = %s" in sql:
            row = self._owned(*params)
            self.rows = [dict(row)] if row else []
        elif sql.startswith("SELECT id, filename") and "ORDER BY created_at DESC" in sql:
            matches = sorted(
                self._filter(sql, params),
                key=lambda item: (item["created_at"], item["id"]),
                reverse=True,
            )
            start = params["offset"]
            self.rows = matches[start : start + params["limit"]]
        elif sql.startswith("DELETE FROM document_chunks"):
            chunks = self.conn.working["chunks"]
            kept = [chunk for chunk in chunks if chunk["material_id"] != params[0]]
            self.rowcount = len(chunks) - len(kept)
            self.conn.working["chunks"] = kept
        elif sql.startswith("DELETE FROM materials"):
            self.rowcount = 1 if materials.pop(params[0], None) else 0
        elif sql.startswith("SELECT dc.id AS chunk_id"):
            self.conn.last_search = (sql, params)
            self.rows = list(self.conn.search_rows)
        else:
            raise AssertionError(f"FakeCursor does not handle this SQL: {sql}")

    def _owned(self, material_id: UUID, user_id: str) -> dict | None:
        row = self.conn.working["materials"].get(material_id)
        return row if row and row["user_id"] == user_id else None

    def _filter(self, sql: str, params: dict) -> list[dict]:
        rows = [dict(row) for row in self.conn.working["materials"].values()]
        if "user_id = %(user_id)s" in sql:
            rows = [row for row in rows if row["user_id"] == params["user_id"]]
        if "LOWER(subject) = LOWER(%(subject)s)" in sql:
            wanted = params["subject"].lower()
            rows = [row for row in rows if (row["subject"] or "").lower() == wanted]
        if "status = %(status)s" in sql:
            rows = [row for row in rows if row["status"] == params["status"]]
        return rows


class FakeConnection:
    """In-memory connection with commit and rollback behavior."""

    def __init__(self) -> None:
        self.committed: dict = {"materials": {}, "chunks": []}
        self.working: dict = deepcopy(self.committed)
        self.search_rows: list[dict] = []
        self.last_search: tuple | None = None
        self._clock = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def cursor(self, row_factory=None) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.committed = deepcopy(self.working)

    def rollback(self) -> None:
        self.working = deepcopy(self.committed)

    def new_material(
        self,
        filename: str,
        title: str,
        subject: str | None,
        content_type: str | None,
        file_size_bytes: int,
        status: str,
        embedding_provider: str | None,
        embedding_model: str | None,
        embedding_dimensions: int | None,
        user_id: str,
    ) -> dict:
        self._clock += timedelta(seconds=1)
        return {
            "id": uuid4(),
            "filename": filename,
            "title": title,
            "subject": subject,
            "content_type": content_type,
            "file_size_bytes": file_size_bytes,
            "status": status,
            "chunk_count": 0,
            "error_message": None,
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
            "embedding_dimensions": embedding_dimensions,
            "user_id": user_id,
            "created_at": self._clock,
            "updated_at": self._clock,
        }

    def seed_material(
        self,
        *,
        title: str,
        subject: str | None = None,
        status: str = "processed",
        chunk_count: int = 0,
        user_id: str = "user-a",
    ) -> UUID:
        row = self.new_material(
            f"{title}.txt", title, subject, "text/plain", 10, status,
            "gemini", "gemini-embedding-001", 768, user_id,
        )
        row["chunk_count"] = chunk_count
        self.working["materials"][row["id"]] = row
        self.working["chunks"].extend(
            {"material_id": row["id"]} for _ in range(chunk_count)
        )
        self.commit()
        return row["id"]


@pytest.fixture
def fake_db() -> FakeConnection:
    return FakeConnection()


@pytest.fixture
def client(fake_db: FakeConnection):
    def override_get_db():
        try:
            yield fake_db
            fake_db.commit()
        except Exception:
            fake_db.rollback()
            raise

    app.dependency_overrides[get_db] = override_get_db
    # Not used as a context manager, so the lifespan (init_db) does not run.
    yield TestClient(app, headers={"X-User-Id": "user-a"})
    app.dependency_overrides.clear()