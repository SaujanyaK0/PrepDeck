import pytest


def test_missing_user_header_returns_401(client):
    del client.headers["X-User-Id"]

    assert client.get("/materials").status_code == 401


def test_user_cannot_see_or_delete_another_users_material(client, fake_db):
    other_id = fake_db.seed_material(title="private", chunk_count=2, user_id="user-b")

    assert client.get("/materials").json() == {"items": [], "total": 0}
    assert client.get(f"/materials/{other_id}").status_code == 404
    assert client.delete(f"/materials/{other_id}").status_code == 404
    assert other_id in fake_db.committed["materials"]
    assert len(fake_db.committed["chunks"]) == 2


@pytest.mark.parametrize("path", ["/search", "/query"])
def test_retrieval_is_scoped_to_the_caller(client, fake_db, monkeypatch, path):
    monkeypatch.setattr(
        "app.services.retriever.embed_query", lambda _question: [0.1] * 768
    )

    assert client.post(path, json={"question": "What is mitosis?"}).status_code == 200
    sql, params = fake_db.last_search
    assert "m.user_id = %(user_id)s" in sql
    assert params["user_id"] == "user-a"