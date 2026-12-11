# PrepDeck

A full-stack RAG study platform built with **Next.js**, **FastAPI**, and **PostgreSQL (`pgvector`)** that ingests student materials for personalized, source-grounded Q&A and interactive study chat.

## Core Features (Starting Scope)
- **Study Material Upload:** Upload study files (starting with PDF or plain text) so the system can extract and index their content.
- **RAG-Backed Question Answering:** Ask questions and get answers retrieved from uploaded study materials.
- **Source Grounding & Citations:** Surface which uploaded document or section backed an answer, and state clearly when the material does not cover a question.
- **Basic Study Chat Thread:** Ask follow-up questions within a conversation view.
- **Basic User Separation:** Scope uploaded materials and chats per user account so data stays isolated.

## Planned Architecture
- `web/` — Next.js frontend and study workspace
- `rag-api/` — FastAPI service for document ingestion, chunking, embeddings, and retrieval
- **PostgreSQL + `pgvector`** — Relational store for users, materials, and chats alongside vector embeddings

## Local Setup (In Progress)
1. Copy `.env.example` to `.env` and add your configuration values.
2. Start PostgreSQL with `pgvector` using `docker-compose.yml`.
3. Run the FastAPI service (`rag-api/`) and Next.js app (`web/`).

## Progress Log
Update this section as milestones are completed:
- [x] Repository initialized and core starting features defined
- [ ] Local environment & database running
- [ ] Document ingestion & vector retrieval working
- [ ] Study chat with citations connected to UI
- [ ] Deployment ready
