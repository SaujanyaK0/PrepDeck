from __future__ import annotations

from functools import lru_cache

from app.config import settings
from app.models.query import RetrievedChunk


class GenerationError(Exception):
    """Raised when grounded answer generation fails."""


_SYSTEM_INSTRUCTION = """You are PrepDeck, a study assistant that answers questions strictly from the provided study material excerpts.
Rules:
1. Rely only on the numbered sources ([1], [2], ...) in the Context section.
2. Cite sources inline using bracketed numbers, e.g., [1] or [1][3].
3. If the provided sources do not contain enough information to answer, say clearly that the uploaded materials do not cover it and do not guess.
4. Keep explanations clear, accurate, and concise for exam/study review."""


@lru_cache(maxsize=4)
def _get_gemini_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def _format_context(chunks: list[RetrievedChunk], max_chars: int) -> str:
    blocks: list[str] = []
    used = 0

    for idx, chunk in enumerate(chunks, start=1):
        page_label = f", p. {chunk.page_number}" if chunk.page_number is not None else ""
        header = (
            f"[{idx}] Title: {chunk.title} | File: {chunk.filename}"
            f"{page_label} | Chunk: {chunk.chunk_index}"
        )
        body = chunk.content.strip()
        block = f"{header}\n{body}"

        separator = "\n\n" if blocks else ""
        projected = used + len(separator) + len(block)
        if projected > max_chars:
            remaining = max_chars - used - len(separator) - len(header) - 20
            if remaining > 80:
                blocks.append(f"{header}\n{body[:remaining].rstrip()}...")
            break

        blocks.append(block)
        used = projected

    return "\n\n".join(blocks)


def generate_answer(
    *,
    question: str,
    chunks: list[RetrievedChunk],
) -> tuple[str, str, str]:
    """Generate a grounded answer from retrieved chunks.

    Returns (answer, provider, model).
    """
    provider = settings.embedding_provider
    model = settings.generation_model

    if not chunks:
        return (
            "I could not find relevant passages in your processed study materials to answer this question.",
            "none",
            model,
        )

    if not settings.gemini_api_key:
        raise GenerationError("GEMINI_API_KEY is not configured for answer generation.")

    context_text = _format_context(chunks, settings.max_context_chars)
    prompt = f"Context:\n{context_text}\n\nQuestion:\n{question.strip()}"

    try:
        from google.genai import types

        client = _get_gemini_client(settings.gemini_api_key)
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
    except Exception as exc:
        raise GenerationError(f"Gemini generation request failed: {exc}") from exc

    answer = (response.text or "").strip()
    if not answer:
        raise GenerationError("Gemini generation returned an empty response.")

    return answer, "gemini" if provider == "gemini" else provider, model