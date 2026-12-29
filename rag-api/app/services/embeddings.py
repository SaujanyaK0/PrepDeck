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


@lru_cache(maxsize=1)
def _get_gemini_client():
    if not settings.gemini_api_key:
        raise EmbeddingError("GEMINI_API_KEY is not configured.")
    from google import genai

    return genai.Client(api_key=settings.gemini_api_key)


@lru_cache(maxsize=1)
def _get_local_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "Local embeddings require 'sentence-transformers' to be installed."
        ) from exc

    return SentenceTransformer(model_name)


def _embed_with_gemini(texts: list[str]) -> list[list[float]]:
    from google.genai import types

    client = _get_gemini_client()
    model = settings.embedding_model
    dims = settings.embedding_dimensions
    vectors: list[list[float]] = []

    config = types.EmbedContentConfig(output_dimensionality=dims)
    if model == "gemini-embedding-001":
        config = types.EmbedContentConfig(
            output_dimensionality=dims,
            task_type="RETRIEVAL_DOCUMENT",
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


def embed_chunks(chunks: list[DocumentChunk]) -> list[DocumentChunk]:
    """Populate embedding vectors on each DocumentChunk in place and return the list."""
    if not chunks:
        return []

    texts = [chunk.content for chunk in chunks]
    provider = settings.embedding_provider

    if provider == "gemini":
        vectors = _embed_with_gemini(texts)
    elif provider == "local":
        vectors = _embed_with_local(texts)
    else:
        raise EmbeddingError(f"Unsupported EMBEDDING_PROVIDER '{provider}'.")

    for chunk, vector in zip(chunks, vectors, strict=True):
        chunk.embedding = vector

    return chunks