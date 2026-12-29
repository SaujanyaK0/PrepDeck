from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from app.config import settings


class DocumentParseError(Exception):
    """Base error for document validation or text extraction failures."""


class UnsupportedFileError(DocumentParseError):
    """Raised when the uploaded file type is not allowed."""


class FileTooLargeError(DocumentParseError):
    """Raised when the uploaded file exceeds the configured limit."""


class EmptyDocumentError(DocumentParseError):
    """Raised when no usable text could be extracted."""


@dataclass(frozen=True)
class ParsedPage:
    text: str
    page_number: int | None = None


@dataclass(frozen=True)
class ParsedDocument:
    filename: str
    extension: str
    pages: list[ParsedPage]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())


def _normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines()]
    collapsed: list[str] = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank:
                collapsed.append("")
            prev_blank = True
        else:
            collapsed.append(line)
            prev_blank = False
    return "\n".join(collapsed).strip()


def validate_upload(filename: str, size_bytes: int) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise UnsupportedFileError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}")
    if size_bytes <= 0:
        raise EmptyDocumentError("Uploaded file is empty.")
    if size_bytes > settings.max_upload_size_bytes:
        raise FileTooLargeError(
            f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB."
        )
    return ext


def _parse_text_file(data: bytes, extension: str) -> list[ParsedPage]:
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        decoded = data.decode("latin-1")
    cleaned = _normalize_text(decoded)
    if not cleaned:
        raise EmptyDocumentError(f"No readable text found in {extension} file.")
    return [ParsedPage(text=cleaned, page_number=None)]


def _parse_pdf_file(data: bytes) -> list[ParsedPage]:
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as exc:
        raise DocumentParseError(f"Failed to read PDF file: {exc}") from exc

    pages: list[ParsedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = _normalize_text(extracted)
        if cleaned:
            pages.append(ParsedPage(text=cleaned, page_number=idx))

    if not pages:
        raise EmptyDocumentError(
            "No extractable text found in PDF (it may be scanned or image-only)."
        )
    return pages


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    """Validate and extract normalized text from an uploaded study material."""
    ext = validate_upload(filename=filename, size_bytes=len(data))

    if ext in {".txt", ".md"}:
        pages = _parse_text_file(data, ext)
    elif ext == ".pdf":
        pages = _parse_pdf_file(data)
    else:
        raise UnsupportedFileError(f"No parser implemented for '{ext}'.")

    return ParsedDocument(filename=filename, extension=ext, pages=pages)