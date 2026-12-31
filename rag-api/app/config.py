import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _parse_int(value: str | None, default: int, *, min_value: int | None = None) -> int:
    if value is None:
        parsed = default
    else:
        try:
            parsed = int(value)
        except ValueError:
            parsed = default
    if min_value is not None and parsed < min_value:
        return default
    return parsed


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    return [item.strip().lower() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_env: str
    database_url: str
    cors_origins: list[str]

    # Embedding configuration
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    gemini_api_key: str | None

    # Upload & chunking defaults
    max_upload_size_mb: int
    allowed_extensions: list[str]
    chunk_size: int
    chunk_overlap: int

    # Retrieval & generation defaults
    retrieval_top_k: int
    retrieval_min_similarity: float | None
    generation_model: str
    max_context_chars: int

    # Maintenance
    processing_stale_ttl_minutes: int

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


def load_settings() -> Settings:
    return Settings(
        app_name=os.getenv("APP_NAME", "PrepDeck"),
        app_env=os.getenv("APP_ENV", "development"),
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql://prepdeck:prepdeck@localhost:5432/prepdeck",
        ),
        # Browsers send origins without a trailing slash, so strip any.
        cors_origins=[
            origin.rstrip("/")
            for origin in _parse_csv(
                os.getenv("CORS_ORIGINS"),
                ["http://localhost:3000", "http://127.0.0.1:3000"],
            )
        ],
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "gemini").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip(),
        embedding_dimensions=_parse_int(
            os.getenv("EMBEDDING_DIMENSIONS"), 768, min_value=1
        ),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        max_upload_size_mb=_parse_int(
            os.getenv("MAX_UPLOAD_SIZE_MB"), 15, min_value=1
        ),
        allowed_extensions=_parse_csv(
            os.getenv("ALLOWED_EXTENSIONS"), [".pdf", ".txt", ".md"]
        ),
        chunk_size=_parse_int(os.getenv("CHUNK_SIZE"), 800, min_value=1),
        chunk_overlap=_parse_int(os.getenv("CHUNK_OVERLAP"), 150, min_value=0),
        retrieval_top_k=_parse_int(
            os.getenv("RETRIEVAL_TOP_K"), 5, min_value=1
        ),
        retrieval_min_similarity=_parse_optional_float(
            os.getenv("RETRIEVAL_MIN_SIMILARITY")
        ),
        generation_model=os.getenv("GENERATION_MODEL", "gemini-2.5-flash").strip(),
        max_context_chars=_parse_int(
            os.getenv("MAX_CONTEXT_CHARS"), 12000, min_value=500
        ),
        processing_stale_ttl_minutes=_parse_int(
            os.getenv("PROCESSING_STALE_TTL_MINUTES"), 15, min_value=1
        ),
    )


settings = load_settings()