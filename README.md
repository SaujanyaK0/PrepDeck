# PrepDeck

**PrepDeck** is a Retrieval-Augmented Generation (RAG) study platform intended to help students organize learning materials and ask questions grounded in their own documents.

The repository snapshot described here contains the initial FastAPI ingestion service and PostgreSQL/pgvector setup. The Next.js study workspace, retrieval-based question answering, chat threads, authentication, and user-level data isolation are part of the stated product scope/roadmap; they are not present in the supplied directory record as implemented components.

## Project status

### Implemented in the supplied backend snapshot

- FastAPI application and `/health` endpoint.
- Study-material upload endpoint for PDF, TXT, and Markdown files.
- Text extraction and normalization.
- Overlapping text chunking with page metadata where available.
- Embedding generation through Gemini, with an optional Sentence Transformers local provider.
- PostgreSQL persistence of material records, chunks, metadata, and vectors.
- Material listing and material-detail endpoints.
- Docker Compose configuration for PostgreSQL 17 with pgvector.

### Planned or not shown in the supplied snapshot

- Next.js frontend (`web/` is described in the architecture but is absent from the supplied tree).
- Similarity-search/retrieval endpoint and RAG answer generation.
- Citation assembly and source-grounded study chat.
- Authentication, user accounts, and per-user authorization/isolation.
- Chat/thread persistence and deployment configuration.

See [DOCUMENTATION.md](DOCUMENTATION.md) for the architecture, API reference, data model, setup, limitations, and development notes.

## Architecture

```text
Student / Client
      |
      | (planned)
      v
Next.js study workspace
      |
      | HTTP / JSON + multipart upload
      v
FastAPI RAG API
  |-- materials routes
  |-- document parser
  |-- text chunker
  |-- embedding service
      |
      v
PostgreSQL 17 + pgvector
  |-- materials
  |-- document_chunks (VECTOR embeddings)
```

The diagram includes the intended frontend connection. In the supplied repository record, only the `rag-api/` service and database configuration are present.

## Repository layout

```text
saujanyak0-prepdeck/
├── README.md
├── docker-compose.yml
├── LICENSE
└── rag-api/
    ├── requirements.txt
    ├── .env.example
    └── app/
        ├── __init__.py
        ├── config.py
        ├── db.py
        ├── main.py
        ├── models/
        │   ├── __init__.py
        │   └── material.py
        ├── routes/
        │   ├── __init__.py
        │   └── materials.py
        └── services/
            ├── __init__.py
            ├── chunker.py
            ├── embeddings.py
            └── parser.py
```

## Requirements

- Python version compatible with the installed FastAPI, Pydantic, psycopg, and Google Gen AI packages.
- Docker Engine and Docker Compose.
- PostgreSQL 17 with the pgvector extension (provided by the configured container image).
- A Gemini API key when `EMBEDDING_PROVIDER=gemini`.
- For local embeddings, install `sentence-transformers` and select a compatible model.

## Local setup

### 1. Start PostgreSQL and pgvector

From the repository root:

```bash
docker compose up -d db
```

The Compose service publishes PostgreSQL on `127.0.0.1:5432` and creates the `prepdeck` database and user using the development credentials in `docker-compose.yml`.

Check container status:

```bash
docker compose ps
```

### 2. Configure the API

```bash
cd rag-api
cp .env.example .env
```

Edit `.env`. At minimum, provide a valid `GEMINI_API_KEY` if using Gemini embeddings.

Example configuration:

```dotenv
APP_NAME=PrepDeck RAG API
APP_ENV=development
DATABASE_URL=postgresql://prepdeck:prepdeck@localhost:5432/prepdeck

EMBEDDING_PROVIDER=gemini
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIMENSIONS=768
GEMINI_API_KEY=your_gemini_api_key_here

MAX_UPLOAD_SIZE_MB=15
ALLOWED_EXTENSIONS=.pdf,.txt,.md
CHUNK_SIZE=800
CHUNK_OVERLAP=150
```

Do not commit `.env` or real credentials to version control.

### 3. Install Python dependencies

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the listed dependencies:

```bash
pip install -r requirements.txt
```

The requirements file lists `google-genai` and comments out `sentence-transformers`. Install `sentence-transformers` separately if the local provider is selected.

### 4. Start the API

From the `rag-api/` directory:

```bash
uvicorn app.main:app --reload
```

The API is expected at `http://127.0.0.1:8000`.

FastAPI's interactive API documentation is normally available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

### 5. Check service health

```bash
curl http://127.0.0.1:8000/health
```

A healthy response reports `"status": "ok"` and `"database": "connected"`. The endpoint also returns the configured embedding provider.

## API overview

| Method | Endpoint                   | Purpose                                                 |
| ------ | -------------------------- | ------------------------------------------------------- |
| `GET`  | `/health`                  | Check database connectivity and API health state        |
| `POST` | `/materials`               | Upload, parse, chunk, embed, and store a study material |
| `GET`  | `/materials`               | List materials; optionally filter by subject            |
| `GET`  | `/materials/{material_id}` | Retrieve one material record                            |

### Upload a material

The upload endpoint accepts `multipart/form-data`:

- `file` (required): PDF, TXT, or Markdown file.
- `title` (optional): display title; defaults to the uploaded filename without its extension.
- `subject` (optional): subject label.

Example:

```bash
curl -X POST "http://127.0.0.1:8000/materials" \
  -F "file=@./lecture-notes.pdf" \
  -F "title=Lecture Notes" \
  -F "subject=Computer Science"
```

On successful processing, the response contains a `material` record and a message reporting the number of chunks processed. The material status becomes `processed`.

### List materials

```bash
curl "http://127.0.0.1:8000/materials"
```

Filter by subject:

```bash
curl "http://127.0.0.1:8000/materials?subject=Computer%20Science"
```

### Get a material

```bash
curl "http://127.0.0.1:8000/materials/<material-uuid>"
```

## Processing pipeline

1. The API reads the uploaded file and creates a material record in `processing` state.
2. The parser validates the extension and file size.
3. PDF pages are extracted individually; TXT and Markdown content is decoded as UTF-8 with a Latin-1 fallback.
4. Text is normalized to reduce inconsistent line endings and repeated blank lines.
5. The chunker splits page text into overlapping chunks, preferring paragraph, line, sentence, and whitespace boundaries.
6. The embedding service generates a vector for every chunk and validates its configured dimensionality.
7. Chunk content, metadata, and embeddings are inserted into `document_chunks`.
8. The material record is updated to `processed` with its chunk count. Processing failures are recorded as `failed` with an error message.

## Configuration reference

| Variable               |                           Default in code/example | Description                                        |
| ---------------------- | ------------------------------------------------: | -------------------------------------------------- |
| `APP_NAME`             | `PrepDeck` in code; `PrepDeck RAG API` in example | FastAPI application title                          |
| `APP_ENV`              |                                     `development` | Environment label                                  |
| `DATABASE_URL`         |                        Local Compose database URL | PostgreSQL connection string                       |
| `EMBEDDING_PROVIDER`   |                                          `gemini` | Provider selector: `gemini` or `local`             |
| `EMBEDDING_MODEL`      |                            `gemini-embedding-001` | Provider model identifier                          |
| `EMBEDDING_DIMENSIONS` |                                             `768` | Required vector length; must match database column |
| `GEMINI_API_KEY`       |                                             unset | Gemini credential                                  |
| `MAX_UPLOAD_SIZE_MB`   |                                              `15` | Maximum accepted upload size                       |
| `ALLOWED_EXTENSIONS`   |                                   `.pdf,.txt,.md` | Comma-separated allowed extensions                 |
| `CHUNK_SIZE`           |                                             `800` | Maximum target chunk length in characters          |
| `CHUNK_OVERLAP`        |                                             `150` | Character overlap between adjacent chunks          |

## Database

The API initializes the `vector` extension and creates two tables at application startup:

- `materials`: uploaded-file metadata and processing state.
- `document_chunks`: ordered text chunks, JSON metadata, and a pgvector embedding.

The schema and field details are documented in [DOCUMENTATION.md](DOCUMENTATION.md).

## Known implementation checks before relying on this snapshot

The supplied directory record contains two apparent model-field naming/keyword inconsistencies that should be corrected and tested:

1. `MaterialUploadMetadata` uses `Field(derault=None, ...)`; the keyword appears intended to be `default=None`.
2. `DocumentChunk` declares `chuck_index`, while the chunker constructs it using `chunk_index`. These names need to match or chunk creation will fail validation.

Also verify that the actual source files match the supplied directory record, run automated tests, and confirm the Gemini model's requested output dimensions are supported. The snapshot does not show a retrieval query, answer-generation route, authentication, or chat implementation; embeddings being stored does not by itself provide end-user RAG question answering.

## Development roadmap

The original project scope identifies these next milestones:

- [ ] Local environment and database running.
- [ ] Document ingestion and vector retrieval working.
- [ ] Study chat with citations connected to the UI.
- [ ] Deployment readiness.

Further recommended milestones include adding automated tests, authentication and per-user access control, deletion/re-indexing workflows, observability, and production secret management.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).

---

**Project:** PrepDeck  
**Copyright:** © 2026 Saujanya Koirala
