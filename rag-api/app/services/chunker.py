from app.config import settings
from app.models.material import DocumentChunk
from app.services.parser import ParsedDocument


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        target_end = min(start + chunk_size, length)
        end = target_end

        if target_end < length:
            window = cleaned[start:target_end]
            # Prefer breaking at paragraph, sentence, or whitespace boundaries.
            candidates = [
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind(" "),
            ]
            best_break = max(candidates)
            if best_break > int(chunk_size * 0.5):
                end = start + best_break + (2 if best_break in {window.rfind(". "), window.rfind("? "), window.rfind("! ")} else 1)

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_document(
    document: ParsedDocument,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Split a ParsedDocument into ordered DocumentChunk records with metadata."""
    size = settings.chunk_size if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

    if size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page in document.pages:
        pieces = _split_text_with_overlap(page.text, chunk_size=size, chunk_overlap=overlap)
        for piece in pieces:
            metadata: dict[str, object] = {
                "filename": document.filename,
                "extension": document.extension,
            }
            if page.page_number is not None:
                metadata["page_number"] = page.page_number

            chunks.append(
                DocumentChunk(
                    chunk_index=chunk_index,
                    content=piece,
                    metadata=metadata,
                    embedding=None,
                )
            )
            chunk_index += 1

    return chunks