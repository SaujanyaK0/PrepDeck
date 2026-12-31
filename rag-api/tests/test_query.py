from uuid import uuid4

import pytest

from app.services.embeddings import EmbeddingError
from app.services.generator import GenerationError


def _fake_embed_query(_question: str) -> list[float]:
    return [0.1] * 768


def test_query_with_no_chunks_abstains(client, monkeypatch):
    monkeypatch.setattr("app.services.retriever.embed_query", _fake_embed_query)

    response = client.post("/query", json={"question": "What is mitosis?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("I could not find relevant passages")
    assert body["citations"] == []
    assert body["chunks_retrieved"] == 0
    assert body["provider"] == "none"


@pytest.mark.parametrize("path", ["/query", "/search"])
def test_embedding_error_maps_to_502(client, monkeypatch, path):
    def fail_embedding(_question):
        raise EmbeddingError("provider unavailable")

    monkeypatch.setattr("app.services.retriever.embed_query", fail_embedding)

    response = client.post(path, json={"question": "What is mitosis?"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Embedding provider failed while searching materials."


def test_generation_error_maps_to_502(client, fake_db, monkeypatch):
    fake_db.search_rows = [
        {
            "chunk_id": uuid4(),
            "material_id": uuid4(),
            "title": "Biology notes",
            "filename": "bio.txt",
            "chunk_index": 0,
            "content": "Cells divide by mitosis.",
            "metadata": {},
            "similarity": 0.9,
        }
    ]

    def fail_generation(**_kwargs):
        raise GenerationError("model unavailable")

    monkeypatch.setattr("app.services.retriever.embed_query", _fake_embed_query)
    monkeypatch.setattr("app.routes.query.generate_answer", fail_generation)

    response = client.post("/query", json={"question": "What is mitosis?"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Generation provider failed while synthesizing answer."