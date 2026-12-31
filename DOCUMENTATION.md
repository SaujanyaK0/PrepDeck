# PrepDeck technical documentation

## Architecture

```text
Next.js workspace (web/)
        |  HTTP JSON and multipart, X-User-Id header
        v
FastAPI (rag-api/)
  materials routes: parser -> chunker -> embeddings
  query routes:     query embedding -> retriever -> generator (Gemini)
        |  psycopg connection pool
        v
PostgreSQL 17 + pgvector
  materials (owned by user_id) -> document_chunks
```

Chunks have no owner column. They are scoped through their material's `user_id`.

## Setup

```bash
docker compose up -d db
cd rag-api
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --reload
```

In a second terminal:

```bash
cd web
cp .env.local.example .env.local
npm install
npm run dev
```

Tests (from `rag-api/`): `python -m pytest tests`

## Environment variables

### API (`rag-api/.env`)

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `PrepDeck` | API title |
| `APP_ENV` | `development` | `X-User-Id` is accepted only in `development` |
| `DATABASE_URL` | local Compose database | PostgreSQL connection string |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed browser origins |
| `EMBEDDING_PROVIDER` | `gemini` | `gemini` or `local` |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `768` | Must match the vector column |
| `GEMINI_API_KEY` | unset | Needed for answer generation and Gemini embeddings |
| `MAX_UPLOAD_SIZE_MB` | `15` | Upload limit |
| `ALLOWED_EXTENSIONS` | `.pdf,.txt,.md` | Allowed file types |
| `CHUNK_SIZE` | `800` | Chunk length in characters |
| `CHUNK_OVERLAP` | `150` | Overlap in characters |
| `RETRIEVAL_TOP_K` | `5` | Default number of chunks |
| `RETRIEVAL_MIN_SIMILARITY` | unset | Optional similarity cutoff |
| `GENERATION_MODEL` | `gemini-2.5-flash` | Answer model |
| `MAX_CONTEXT_CHARS` | `12000` | Context limit for generation |
| `PROCESSING_STALE_TTL_MINUTES` | `15` | Age before a stuck upload can be reset |

### Web (`web/.env.local`)

| Variable | Purpose |
|---|---|
| `NEXT_PUBLIC_RAG_API_URL` | API base URL |
| `NEXT_PUBLIC_DEV_USER_ID` | Development user ID, visible in the browser |

## Endpoints

All except `/health` require `X-User-Id` (1 to 128 characters: letters, digits, `. _ @ : -`).

| Method and path | Purpose |
|---|---|
| `GET /health` | Database status and embedding provider |
| `POST /materials` | Upload `file`, optional `title` and `subject` (201) |
| `GET /materials` | List; `subject`, `status`, `limit` (1-100, default 20), `offset` |
| `GET /materials/{id}` | One material |
| `DELETE /materials/{id}` | Delete a material and its chunks |
| `POST /materials/{id}/stale-reset` | Fail a `processing` record older than the TTL |
| `POST /search` | Matching chunks as citations |
| `POST /query` | Grounded answer with citations |

`/search` and `/query` take `question` (1-2000 characters) and optional `subject`,
`material_ids` (up to 50) and `top_k` (1-20). Each request is independent.

Common errors: `400` file type, `401` missing or invalid user ID, `404` not found or
not yours, `409` reset or upload conflict, `413` too large, `422` invalid input or
unreadable document, `502` embedding or generation failure, `503` authentication not
configured.

## Upgrading existing data

The API adds `user_id` at startup. Older rows have no owner and are hidden from
everyone. To assign them to the development user:

```sql
UPDATE materials SET user_id = 'dev-user' WHERE user_id IS NULL;
```

## pgvector HNSW indexing

Without a vector index, search is exact and compares every candidate chunk. That is
fine for small datasets. Add HNSW when measured query latency calls for it:

```sql
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

- Run it outside a transaction, for example in `psql`.
- `vector_cosine_ops` matches the `<=>` operator used by the retriever.
- HNSW on the `vector` type supports up to 2000 dimensions.
- `hnsw.ef_search` (default 40) trades speed for recall.
- Filtering by user, subject or material happens after the index scan, so a search
  can return fewer than `top_k` rows. With pgvector 0.8 or later, consider
  `SET hnsw.iterative_scan = strict_order;`.
- Confirm index use with `EXPLAIN ANALYZE`, and compare results with exact search.

## Security limitations

- **There is no authentication.** Any caller can send any `X-User-Id`. Scoping
  prevents accidental mixing, not deliberate access. Do not expose this publicly.
- `APP_ENV` defaults to `development`, so set it explicitly when deploying.
  Other values disable user endpoints until real token verification is added in
  `app/deps.py`.
- Isolation is enforced by application queries, not PostgreSQL row-level security.
- There is no rate limiting, per-user quota or malware scanning.
- Uploaded text is sent to Gemini when Gemini embeddings or generation are used.
- Uploaded documents can contain instructions that influence model answers.
- Compose database credentials are for development only.

## Other limitations

- Scanned PDFs are not OCR-processed.
- Changing the embedding model requires re-embedding; changing dimensions also
  requires a schema migration.
- Uploads are processed within the request and hold a database connection.