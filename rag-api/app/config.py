import os 
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv()


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default 
    try: 
        return int(value)
    except ValueError:
        return default


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    return [item.strip().lower() for item in value.split(",") if item.strip()]



@dataclass(frozen=True)
class Settings:
    app_name: str
    app_env: str
    database_url: str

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
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "gemini").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip(),
        embedding_dimensions=_parse_int(os.getenv("EMBEDDING_DIMENSIONS"), 768),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        max_upload_size_mb=_parse_int(os.getenv("MAX_UPLOAD_SIZE_MB"), 15),
        allowed_extensions=_parse_csv(
            os.getenv("ALLOWED_EXTENSIONS"), [".pdf", ".txt", ".md"]
        ),
        chunk_size=_parse_int(os.getenv("CHUNK_SIZE"), 800),
        chunk_overlap=_parse_int(os.getenv("CHUNK_OVERLAP"), 150),
    )


settings = load_settings()

