from uuid import uuid4

import pytest

from app.routes.materials import _sanitize_filename
from app.services.embeddings import EmbeddingError


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("../../etc/notes.txt", "notes.txt"),
        ("/tmp/uploads/report.pdf", "report.pdf"),
        ("bad\x00na\x1fme\x7f.md", "badname.md"),
        ("  spaced.txt  ", "spaced.txt"),
        ("\x00\x01", "untitled"),
        ("   ", "untitled"),
        ("", "untitled"),
        (None, "untitled"),
    ],
)
def test_sanitize_filename(raw_name, expected):
    assert _sanitize_filename(raw_name) == expected


def test_oversized_upload_returns_413(client, fake_db):
    data = b"a" * (1024 * 1024 + 1)

    response = client.post("/materials", files={"file": ("big.txt", data, "text/plain")})

    assert response.status_code == 413
    assert fake_db.committed["materials"] == {}


def test_embedding_failure_marks_material_failed(client, fake_db, monkeypatch):
    def fail_embedding(_chunks):
        raise EmbeddingError("provider unavailable")

    monkeypatch.setattr("app.routes.materials.embed_chunks", fail_embedding)

    response = client.post(
        "/materials",
        files={"file": ("notes.txt", b"Cells divide by mitosis.", "text/plain")},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Embedding provider failed while processing material."
    [row] = fake_db.committed["materials"].values()
    assert row["status"] == "failed"
    assert row["error_message"] == "provider unavailable"
    assert fake_db.committed["chunks"] == []


def test_list_materials_filters_and_paginates(client, fake_db):
    fake_db.seed_material(title="bio-1", subject="Biology")
    fake_db.seed_material(title="bio-2", subject="biology")
    fake_db.seed_material(title="bio-failed", subject="Biology", status="failed")
    fake_db.seed_material(title="math-1", subject="Math")

    response = client.get(
        "/materials",
        params={"subject": " BIOLOGY ", "status": "processed", "limit": 1, "offset": 1},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert [item["title"] for item in body["items"]] == ["bio-1"]


def test_list_materials_offset_past_end(client, fake_db):
    fake_db.seed_material(title="only")

    response = client.get("/materials", params={"offset": 5})

    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 1}


@pytest.mark.parametrize(
    "params",
    [{"limit": 0}, {"limit": 101}, {"offset": -1}, {"status": "unknown"}],
)
def test_list_materials_rejects_invalid_parameters(client, params):
    assert client.get("/materials", params=params).status_code == 422


def test_delete_missing_material_returns_404(client):
    response = client.delete(f"/materials/{uuid4()}")

    assert response.status_code == 404
    assert response.json()["detail"] == "Study material not found."


def test_delete_material_removes_material_and_chunks(client, fake_db):
    material_id = fake_db.seed_material(title="delete-me", chunk_count=2)
    other_id = fake_db.seed_material(title="keep-me", chunk_count=1)

    response = client.delete(f"/materials/{material_id}")

    assert response.status_code == 200
    assert response.json() == {
        "id": str(material_id),
        "deleted_chunks": 2,
        "message": "Study material deleted.",
    }
    assert list(fake_db.committed["materials"]) == [other_id]
    assert fake_db.committed["chunks"] == [{"material_id": other_id}]