<div align="center">

# Presum AI: Dental Study & Research Assistant

**An AI study companion for dental students (BDS, DMD/DDS, residents and postgraduates).**
It answers questions, grounds them in your own textbooks and in PubMed literature, and turns topics into practice MCQs, flashcards and viva questions.

**[Live demo → 34.68.175.253.sslip.io](https://34.68.175.253.sslip.io)**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white)

<img src="docs/images/presum-ai-chat.png" alt="Presum AI chat interface: sidebar with Textbook Library, Study Workflows and recent chats; assistant reply listing what it can help with" width="100%">

</div>

---

## Table of contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [API overview](#api-overview)
- [Testing](#testing)
- [Project status and roadmap](#project-status-and-roadmap)
- [Disclaimer](#disclaimer)

---

## What it does

| Capability | Details |
|---|---|
| **Tutor chat** | Streaming (SSE) answers tailored to the student's level and preferred explanation style. Works for guests; signing in saves chats, PDFs and memory. |
| **Textbook library (RAG)** | Upload PDFs. Pages are triaged (text, table or scanned), extracted with PyMuPDF, Docling or Gemini Vision, chunked and embedded with `BAAI/bge-m3`. Answers cite `[file, p.X]`. |
| **Hybrid retrieval** | Dense pgvector search plus Postgres full-text search, fused with Reciprocal Rank Fusion and reranked by `bge-reranker-v2-m3`. Every query is scoped to the signed-in user. |
| **Scholarly research** | Live search of NCBI PubMed, Europe PMC and Crossref, with systematic reviews and guidelines ranked first. |
| **Web evidence worker** | Fetches ADA, FDA, CDC and DailyMed-style sources behind SSRF guards, `robots.txt` checks and credibility scoring, then compresses them into cited evidence cards. See [WEB_WORKER.md](WEB_WORKER.md). |
| **Study workflows** | MCQs with rationales, flashcards, viva questions, study plans, revision summaries, derivations and comparisons. |
| **Memory** | Student profile, long-term preferences and goals, and learning episodes used to personalise answers. |
| **MCP tool layer** | Allowlisted, audited tools (search, metadata, study generation) exposed at `/api/v1/mcp`. |

## Architecture

```text
             Next.js 16 frontend  (React 19, Tailwind 4, SSE streaming)
                                 │  REST + Server-Sent Events
                                 ▼
┌──────────────────────────── FastAPI backend ────────────────────────────┐
│  Auth (JWT) · Conversations · Documents · Study · Memory · MCP · Health │
│                                                                          │
│  LangGraph pipeline                                                      │
│   memory_retrieval → planner → plan_validator → orchestrator             │
│                         ▲             │ (bounded revisions)   │           │
│                         └─────────────┘                       ▼           │
│        workers (run in parallel where dependencies allow):               │
│        rag · research · web · tutor · mcq · flashcard · direct_answer    │
│                                                               │           │
│                         result_aggregator → memory_update ◄───┘           │
│                                                                          │
│  LLM router: Groq (fast tasks) ⇄ Gemini (long-context / vision),         │
│              with retries and cross-provider fallback                    │
└───────────────┬───────────────────────────┬──────────────────────────────┘
                │                           │
     PostgreSQL 16 + pgvector        Redis ── Celery workers
     users, chats, chunks (HNSW),    (PDF ingestion queue,
     memory, evidence cards          memory consolidation jobs)
```

**Ingestion pipeline:** upload (`202 Accepted`) → page triage → routed extraction → adaptive chunking → `bge-m3` embeddings → pgvector (HNSW) + `tsvector` (GIN).

**Retrieval pipeline:** query → dense top-50 + full-text top-50 → RRF (k=60) → top-20 → cross-encoder rerank → top-5 cited chunks.

More detail: [`app/rag/README.md`](app/rag/README.md) · [`WEB_WORKER.md`](WEB_WORKER.md) · [`MIGRATION_NOTES.md`](MIGRATION_NOTES.md)

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS 4, `react-markdown` |
| API | FastAPI, Pydantic v2, SQLAlchemy 2 (async), Alembic |
| Agents | LangGraph, LangSmith tracing |
| LLMs | Groq and Google Gemini (model IDs set in `.env`) |
| Retrieval | PostgreSQL 16 + pgvector, `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3` |
| Documents | PyMuPDF, Docling, Gemini Vision |
| Background jobs | Celery + Redis |
| Web research | httpx, trafilatura, Playwright (optional), Tavily / Brave / Serper |

## Repository layout

```text
app/
  api/v1/          REST routes (auth, chat, conversations, documents, study, memory, mcp, …)
  graph/           LangGraph state, planner, validator, orchestrator, aggregator, workers/
  llm/             Groq and Gemini clients and the routing/fallback layer
  rag/             Hybrid retriever, reranker, embeddings, query analysis
  documents/       Upload, triage, extractors, chunking and embedding
  research/        PubMed / Europe PMC / Crossref clients and web/ evidence worker
  memory/          Memory service, retrieval, consolidation jobs
  mcp/             Tool registry, security validator, client
  db/              Models and repositories
  workers/         Celery app and tasks
alembic/versions/  Database migrations (001 → 008)
frontend/          Next.js app (src/components, src/services/api.ts)
evaluation/        Golden datasets and evaluation runner
tests/             Unit and integration tests
```

## Getting started

### Prerequisites

- Python 3.12, Node.js 20+
- Docker and Docker Compose (or PostgreSQL 16 with `pgvector` and Redis installed locally)
- A Groq API key and/or a Gemini API key

### 1. Backend

```bash
git clone https://github.com/prachyasuman2396-arch/student_assistant.git
cd student_assistant
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in API keys and a strong JWT_SECRET_KEY
```

Start Postgres and Redis, apply migrations, and run the API:

```bash
docker compose up -d db redis
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

Start the ingestion worker in a second terminal:

```bash
celery -A app.workers.celery_app worker -Q ingestion,dlq --loglevel=info
```

API docs are at <http://localhost:8000/docs> and the health check at <http://localhost:8000/health>.

> **Full stack with Docker:** `docker compose up --build -d` starts Postgres, Redis, the API and a Celery worker. Run `alembic upgrade head` inside the backend container on first start.

### 2. Frontend

```bash
cd frontend
npm install
echo "NEXT_PUBLIC_API_BASE_URL=http://localhost:8000" > .env.local
npm run dev
```

Open <http://localhost:3000>.

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example) for the full list). The most important ones:

| Variable | Purpose |
|---|---|
| `DATABASE_URL` / `DATABASE_SYNC_URL` | Async (`asyncpg`) and sync (`psycopg`) Postgres connection strings |
| `JWT_SECRET_KEY` | **Must** be set to a long random value outside development |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | LLM providers |
| `GROQ_MODEL`, `GEMINI_MODEL`, `GEMINI_VISION_MODEL` | Model IDs used by the router and extractor |
| `CORS_ORIGINS` | Comma-separated frontend origins |
| `CELERY_BROKER_URL` | Redis URL for background jobs |
| `EMBED_MODEL`, `RERANK_MODEL` | Retrieval models (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`) |
| `NCBI_API_KEY`, `TAVILY_API_KEY` | Research and web search providers (optional) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | Tracing (optional) |
| `NEXT_PUBLIC_API_BASE_URL` | Frontend → backend URL (in `frontend/.env.local`) |

## API overview

All routes are under `/api/v1` except `/health`. Interactive docs are served at `/docs`.

| Area | Endpoints |
|---|---|
| Auth | `POST /auth/register` · `POST /auth/login` · `GET /auth/me` |
| Chat | `POST /chat` (`"stream": true` for SSE events `message_start`, `status`, `citation`, `token`, `message_end`) |
| Conversations | `GET/POST /conversations` · `GET /conversations/{id}/messages` · `DELETE /conversations/{id}` |
| Documents | `POST /documents/upload` · `GET /documents` · `GET/DELETE /documents/{id}` |
| Study | `POST /study/quiz` · `/flashcards` · `/viva` · `/plan` · `/summary` · `/derivation` · `/compare` · `GET /study/cards` |
| Profile & memory | `GET/PUT /profile` · `GET/POST/DELETE /memories` · `GET /memory/{semantic,episodic,procedural}` |
| MCP tools | `GET /mcp/tools` · `POST /mcp/execute` · `GET /mcp/audit` |

<details>
<summary>Example: streaming chat request</summary>

```bash
curl -N -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <TOKEN>" \
  -d '{"message": "Compare reversible and irreversible pulpitis", "stream": true}'
```

</details>

## Testing

The test suite runs against a local Postgres (with pgvector) and Redis. Keep HuggingFace offline for unit runs; otherwise the tests try to download several GB of models.

```bash
pip install pytest-timeout
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -v --timeout=60
```

Fast unit tests only:

```bash
pytest -v -m "not slow and not integration"
```

**Current result (Dec 2026):** 138 tests, 130 passing, 7 failing, 1 collection error. The failures are tracked in the roadmap below.

## Project status and roadmap

This is an active project. A code audit in December 2026 found the following known issues, which are being fixed in phases. The full plan with acceptance criteria is in [`FIX_PROMPT.md`](FIX_PROMPT.md).

- **Agent pipeline:** the UI's streaming chat currently uses a simpler classify-then-answer path instead of the full planner → orchestrator graph; state can carry over between turns.
- **Security:** harden outbound fetching (SSRF), add rate limiting and cost caps, require a strong JWT secret at startup.
- **Retrieval:** load embedding and reranker models once per process, add a relevance threshold, fix full-text matching for long queries.
- **Web worker:** the HTML validator rejects pages that use HTML5 tags such as `<main>` and `<article>`; there is also a circular import.
- **Memory:** wire the normalized memory tier end to end and deploy `celery beat` for consolidation.
- **Evaluation:** replace the offline evaluation mode, whose scores are always 1.0 by construction, with an evaluation of the full graph that can actually fail.

Contributions and issues are welcome.

## Disclaimer

Presum AI is an **educational tool** for dental study, revision and literature discovery. It does **not** provide clinical decision support and does not replace the professional judgement of a licensed dentist. Always verify clinical information against current guidelines and primary sources.
