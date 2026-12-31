import math
from functools import lru_cache

from app.config import settings
from app.models.material import DocumentChunk


class EmbeddingError(Exception):
    """Raised when embedding generation fails or returns invalid vectors."""


def _normalize_vector(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in values))
    if norm == 0.0:
        return values
    return [x / norm for x in values]


def _validate_dimensions(vector: list[float], expected_dims: int) -> list[float]:
    if len(vector) != expected_dims:
        raise EmbeddingError(
            f"Embedding dimension mismatch: expected {expected_dims}, got {len(vector)}."
        )
    return vector


@lru_cache(maxsize=4)
def _get_gemini_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


@lru_cache(maxsize=2)
def _get_local_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "Local embeddings require 'sentence-transformers' to be installed."
        ) from exc

    return SentenceTransformer(model_name)


def _embed_with_gemini(texts: list[str], *, task_type: str) -> list[list[float]]:
    if not settings.gemini_api_key:
        raise EmbeddingError("GEMINI_API_KEY is not configured.")

    from google.genai import types

    client = _get_gemini_client(settings.gemini_api_key)
    model = settings.embedding_model
    dims = settings.embedding_dimensions
    vectors: list[list[float]] = []

    config = types.EmbedContentConfig(output_dimensionality=dims)
    if model == "gemini-embedding-001":
        config = types.EmbedContentConfig(
            output_dimensionality=dims,
            task_type=task_type,
        )

    for text in texts:
        try:
            response = client.models.embed_content(
                model=model,
                contents=text,
                config=config,
            )
        except Exception as exc:
            raise EmbeddingError(f"Gemini embedding request failed: {exc}") from exc

        if not response.embeddings or not response.embeddings[0].values:
            raise EmbeddingError("Gemini embedding response contained no vector values.")

        vector = [float(x) for x in response.embeddings[0].values]
        if model == "gemini-embedding-001" and dims != 3072:
            vector = _normalize_vector(vector)

        vectors.append(_validate_dimensions(vector, dims))

    return vectors


def _embed_with_local(texts: list[str]) -> list[list[float]]:
    model = _get_local_model(settings.embedding_model)
    try:
        raw_vectors = model.encode(texts, normalize_embeddings=True)
    except Exception as exc:
        raise EmbeddingError(f"Local embedding generation failed: {exc}") from exc

    vectors: list[list[float]] = []
    for row in raw_vectors:
        vector = [float(x) for x in row]
        vectors.append(_validate_dimensions(vector, settings.embedding_dimensions))
    return vectors


def _embed_texts(texts: list[str], *, task_type: str) -> list[list[float]]:
    if not texts:
        return []

    provider = settings.embedding_provider
    if provider == "gemini":
        return _embed_with_gemini(texts, task_type=task_type)
    if provider == "local":
        return _embed_with_local(texts)
    raise EmbeddingError(f"Unsupported EMBEDDING_PROVIDER '{provider}'.")


def embed_query(query: str) -> list[float]:
    """Embed a single retrieval query using the active provider and dimensions."""
    cleaned = query.strip()
    if not cleaned:
        raise EmbeddingError("Query text cannot be empty.")

    vectors = _embed_texts([cleaned], task_type="RETRIEVAL_QUERY")
    return vectors[0]


def embed_chunks(chunks: list[DocumentChunk]) -> list[DocumentChunk]:
    """Populate embedding vectors on each DocumentChunk in place and return the list."""
    if not chunks:
        return []

    texts = [chunk.content for chunk in chunks]
    vectors = _embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    for chunk, vector in zip(chunks, vectors, strict=True):
        chunk.embedding = vector

    return chunks