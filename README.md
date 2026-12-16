# Dental AI Study & Research Assistant 🦷🤖

A production-oriented, ChatGPT-like pedagogical study and research assistant designed specifically for dental students (BDS, DMD/DDS, dental residents, and postgraduates).

The system features a **Planner–Orchestrator–Multi-Agent Architecture with Persistent Memory** using LangGraph, an intelligent dual-LLM router (Groq + Google Gemini), pgvector-backed semantic document RAG (using PyMuPDF), live scholarly biomedical research retrieval (NCBI PubMed & Europe PMC), active-recall study tools (MCQs and flashcards), and normalized 4-tier memory (working, semantic, episodic and procedural, with scheduled consolidation, decay and archiving).

---

## 🏛️ System Architecture

```
Student Query + Context
          │
          ▼
┌────────────────────────────────────────────────────────┐
│               1. Memory Retrieval Node                 │
│  - Short-Term: Thread checkpoints & message window     │
│  - Semantic: User preferences, learning goals (pgvector)│
│  - Episodic: Relevant past quiz scores & struggles     │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│                  2. Planner Agent                      │
│  - Dynamic task decomposition using Pydantic schema    │
│  - Determines workers, dependencies, parallelizability │
│  - Direct execution bypass for trivial single-turn Qs  │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│                 3. Plan Validator                      │
│  - Validates DAG: cycle detection (Kahn's / DFS)       │
│  - Validates registered workers & dependency IDs       │
│  - Bounded retry loop (max 2 revisions) on invalid plan│
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│           4. Deterministic Orchestrator                │
│  - Evaluates dependency readiness in execution state   │
│  - Dispatches executable tasks concurrently in parallel │
│  - Enforces concurrency limits, timeouts & retries     │
└──────┬──────────────────┬───────────────────┬──────────┘
       │                  │                   │
       ▼ (Parallel)       ▼ (Parallel)        ▼ (Sequential / Dependent)
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  RAG Worker  │   │Research Worker│  │ Tutor Worker │ ... (MCQ / Flashcard)
└──────┬───────┘   └──────┬───────┘   └──────┬───────┘
       │                  │                  │
       └──────────────────┴──────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│              5. Result Aggregator Node                 │
│  - Collects worker outputs (with state reducer)        │
│  - Merges evidence dossier & citation metadata         │
│  - Synthesizes final pedagogical response              │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│     6. Memory Update (background, after the answer)    │
│  - One episodic event per turn (NormalizedMemoryUpdater)│
│  - Classifier proposes durable goals/preferences       │
│  - Strict tenant isolation; consolidation dedups later │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
                     Final Answer
```

### Key Pillars
1. **Intelligent Dual-LLM Router:**
   - **Groq (`openai/gpt-oss-120b`, fast tier `openai/gpt-oss-20b`):** Ultra-fast definitions, query classification, lightweight MCQ/flashcard generation, and conversational follow-ups.
   - **Google Gemini (`gemini-3.8-flash`, fast tier `gemini-3.5-flash-lite`; vision extraction `gemini-3.8-flash`):** High-context multi-paper research synthesis, complex biological reasoning, and multimodal dental imagery.
   - Model IDs are settings (`GROQ_MODEL`, `GROQ_FAST_MODEL`, `GEMINI_MODEL`, `GEMINI_FLASH_MODEL`, `GEMINI_VISION_MODEL`). At startup they are checked against each provider's model list when an API key is set; in production a missing model stops startup.
   - **Bounded Fallback & Retries:** Exponential backoff for rate limits (`429`) and transient errors, graceful cross-provider fallback.
2. **PostgreSQL & pgvector Vector Storage:**
   - Cosine distance similarity search (`<=>`) on uploaded PDF chunks.
   - Strict multi-tenant user isolation enforced on every query.
   - 1-indexed page-level citation tracking (`[Cohen's Pathways of the Pulp, p. 142]`).
3. **Scholarly Biomedical Literature:**
   - Real-time querying against NCBI PubMed E-utilities and Europe PMC REST APIs.
   - Priority ranking of Systematic Reviews, Meta-Analyses, and Clinical Practice Guidelines.
   - Sanitization of untrusted research text to prevent prompt injection.
4. **Active-Recall Study Engine:**
   - Board exam MCQs (INBDE, NDEB, BDS) with detailed rationales for correct answers and distractors.
   - High-yield active-recall flashcards persisted in PostgreSQL.
5. **Adaptive Multi-Extractor Ingestion & Hybrid RAG:**
   - **Page-Level Triage** (`PyMuPDF` first pass) routes pages to `pymupdf` (text), `docling` (tables, with Marker/Unstructured fallback), `gemini` (200 DPI vision for scans/diagrams), or `mixed`.
   - **Bi-Encoder + Hybrid Retrieval**: `BAAI/bge-m3` dense (1024-dim HNSW) + sparse BM25 (`content_tsv` GIN `ts_rank_cd`) fused with RRF (`k=60`) and reranked with `BAAI/bge-reranker-v2-m3` to top-5 chunks.
   - **Async Celery + Redis Queue**: `/api/v1/documents/upload` returns `202 Accepted` immediately with SHA-256 + `user_id` idempotency.
   - **LangSmith Observability**: Full span tracing from API entry through retrieval steps and LLM calls.

### Ingestion & Retrieval Pipelines
See [`ARCHITECTURE.md`](ARCHITECTURE.md) for full details.

```
PDF Upload (202 queued) ─► Page Triage (PyMuPDF) ─┬─► pymupdf (text)
                                                  ├─► docling (tables -> MD)
                                                  ├─► gemini (200 DPI vision)
                                                  └─► mixed (merged in order)
  ─► Adaptive Chunker ─► BAAI/bge-m3 (dense+sparse) ─► pgvector (HNSW + GIN)

Query ─► bge-m3 ─┬─► Dense Top-50 (pgvector <=>)
                 └─► Sparse Top-50 (ts_rank_cd)
                   ─► RRF (k=60, top-20) ─► bge-reranker-v2-m3 ─► Top-5 ─► LLM
```

### Makefile Targets & Evaluation
- `make up`: Start Postgres+pgvector, Redis, Celery worker, and FastAPI (`docker compose up --build -d`).
- `make dev-services`: Start only Postgres and Redis, published on 127.0.0.1, for local development and integration tests.
- `make migrate`: Run `alembic upgrade head` (in compose this is the one-shot `migrate` service, which runs before the API and workers start).
- `make models`: Download the embedding and reranker weights (~4.3 GB) into the Hugging Face cache. The API loads them once at startup (in production a missing model stops startup); integration retrieval tests need them.
- `make test`: Run unit tests offline (`pytest -v -m "not integration"`; sockets are blocked).
- `make test-integration`: Run integration tests against real Postgres+pgvector and Redis (`pytest -m integration --integration`), including the retrieval quality/load benchmark (recall@5, p95 latency, memory; results in `evaluation/results/retrieval_benchmark.json`).
- `make lint`: Run `ruff` and `mypy app/`.
- `make eval`: Run the 30-item golden dental Q&A evaluation harness (`evaluation/run_eval.py`) measuring faithfulness, citation precision, and answer relevancy.
- `make ingest FILE=path/to/book.pdf`: Run page-level triage on a local PDF.

### Additional Environment Variables
See `.env.example` for all tunables (`PYMUPDF_DPI`, `EXTRACTION_CONCURRENCY`, `EMBED_MODEL`, `RERANK_MODEL`, `CELERY_BROKER_URL`, `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `TAU_PREFERENCE`, `TAU_GOAL`, `TAU_KNOWLEDGE_STATE`, `SEMANTIC_DEDUP_COSINE`).

---

## 🧠 Normalized 4-Tier Memory & Consolidation Architecture

```mermaid
erDiagram
    USERS ||--|| USER_PROFILES : has
    USERS ||--o{ SEMANTIC_MEMORIES : owns
    SEMANTIC_MEMORIES ||--|| SEMANTIC_MEMORY_EMBEDDINGS : vector_1024
    SEMANTIC_MEMORIES ||--o{ SEMANTIC_MEMORY_SOURCES : provenance
    USERS ||--o{ EPISODIC_EVENTS : logs
    EPISODIC_EVENTS ||--|| EPISODIC_EVENT_EMBEDDINGS : vector_1024
    USERS ||--o{ PROCEDURAL_MEMORIES : learns
    PROCEDURAL_MEMORIES ||--|| PROCEDURAL_MEMORY_EMBEDDINGS : vector_1024
    PROCEDURAL_MEMORIES ||--o{ PROCEDURAL_MEMORY_INVOCATIONS : tracks
    USERS ||--o{ CONSOLIDATION_JOBS : audits
```

### Consolidation Schedule (`app/memory/consolidation/beat_schedule.py`)

| Schedule | Job Type | Purpose |
|---|---|---|
| Every hour (`0 * * * *`) | `episodic_to_semantic` | Extract candidate semantic facts from new `episodic_events` (cosine > 0.92 merge) |
| Daily 02:00 | `semantic_decay_dedup` | Exponential confidence decay (`exp(-dt/tau)`), pairwise merge (> 0.95), soft-deactivate |
| Daily 03:00 | `knowledge_state_update` | Recompute per-topic mastery & trend from 7-day `quiz_responses` + `flashcard_reviews` |
| Weekly Sun 04:00 | `procedural_extraction` | Mine recurring >=3-step patterns, insert inactive, activate only after backtest (>=3/5) |
| Daily 05:00 | `archive_forgotten` | Move inactive memories >90d into `archived_semantic_memories` / `archived_procedural_memories` |
| Daily 06:00 | `flashcard_review_consolidation` | Roll up new `flashcard_reviews` since the last rollup into one `episodic_events` row |
| Hourly :30 | `embed_missing` | Embed semantic memories with no vector from the current model (backfills, model changes) |
| Daily 07:00 | `retention` | Delete episodic events and archived memories past their retention period |

Beat runs as its own compose service (`celery_beat`) and sends these to the `consolidation` queue,
served by `celery_consolidation` (never the ingestion worker). Each job type takes a Redis lock,
so overlapping runs are skipped, and runs user by user in separate transactions.

### How memory is written and read
- **Writes** go through `NormalizedMemoryUpdater` only: one `study_session` event per chat turn
  (written after the response is sent), a candidate semantic memory when a small classifier
  finds a durable fact in a first-person message, `quiz_completed` when a quiz is **answered**
  (`POST /api/v1/study/attempts/{id}/submit`), and flashcard reviews
  (`POST /api/v1/study/flashcards/{id}/reviews`). "Remember this" is `POST /api/v1/memories`.
- **Reads** (`NormalizedMemoryRetriever`): style preferences apply to every answer; goals, facts
  and knowledge state are found by pgvector similarity and kept only if the reranker judges them
  relevant (`MEMORY_RERANK_MIN_SCORE`); similar past events are included.
- **Student control**: `GET/POST/PATCH/DELETE /api/v1/memories`, `GET/DELETE /api/v1/memories/{tier}`
  (episodic, procedural, archived) and `DELETE /api/v1/memories?confirm=delete-all-my-memories`
  (every tier, the archives, web evidence and the retired legacy tables).

---

## 🌐 Web Worker (`app/research/web/`)

Peer worker under the Deterministic Orchestrator for fetching, validating, compressing, and corroborating general-web dental/medical guidelines (ADA, FDA, CDC, DailyMed) and recent news. See [WEB_WORKER.md](WEB_WORKER.md) for the full architecture diagram, 7-layer validation & SSRF security model, credibility rubric, environment variables, and incident runbooks.

- **Planner Dispatch Rules**: Included for queries mentioning `"latest"`, `"guidelines"`, `"current recommendation"`, `"recent"`, `"FDA"`, `"ADA"`, `"drug label"`, `"package insert"`, `"news"`, or licensure; runs in parallel with `"research"` (PubMed) when evidence synthesis is requested.
- **Security & Isolation**: `https://`-only SSRF guard with DNS IP pinning, `robots.txt` respect, nonce-delimited `<untrusted_data>` fencing of page text (`app/prompts/fencing.py`), per-user daily caps in Redis (`WEB_WORKER_PER_USER_DAILY_CAP`), and `user_id`-scoped `web_evidence_cards` in PostgreSQL + pgvector.

---

## 🔒 Security model

- **Outbound fetches** (web worker, robots.txt, MCP `fetch_web_page`, Playwright sub-requests) go through
  `app/core/safe_http.py`: https on port 443 only, every DNS answer must be a public address, the connection is
  pinned to the validated IP, and each redirect is re-validated. Playwright is off by default.
- **Auth:** chat requires login. Access tokens last 15 minutes; refresh tokens are single-use httpOnly cookies,
  and reuse revokes every session (`users.token_version`). Login lockout and a password policy apply.
- **Limits:** Redis-backed per-user and per-IP rate limits (fail closed), per-request and daily LLM token
  budgets, server-side caps on every LLM-chosen size, upload page caps and a vision page budget.
- **Prompt injection:** untrusted text (documents, papers, web pages, tool output, history, memories,
  profile) goes in nonce-delimited `<untrusted_data>` blocks under an explicit instruction hierarchy, never in
  the system prompt. Memory writes are validated on every path.
- **Config:** startup fails outside development on default or weak secrets, password-less Redis or `*` CORS.
  Errors return a request ID, never internals.

See [MIGRATION_NOTES.md](MIGRATION_NOTES.md) for what changed for clients and deployments.

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.12+
- Docker & Docker Compose (or a local PostgreSQL instance with `pgvector` enabled)

### 2. Environment Setup
Clone the repository and create a Python 3.12 virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.lock   # pinned runtime + dev deps; use requirements.lock for runtime only
```

Dependency ranges live in `requirements.txt` (runtime) and `requirements-dev.txt` (tests, lint). The `.lock` files pin exact versions; regenerate them with `make lock` after changing a range.

Copy the environment template:
```bash
cp .env.example .env
```
Fill in your credentials in `.env`:
- `GROQ_API_KEY`: Your Groq API key.
- `GEMINI_API_KEY`: Your Google Gemini API key.
- `DATABASE_URL`: PostgreSQL async connection string.
- `DATABASE_SYNC_URL`: PostgreSQL sync connection string (for Alembic).

---

## 🐳 Docker Deployment

The simplest way to run the entire stack (PostgreSQL with `pgvector`, Redis, Celery worker, FastAPI) is with Docker Compose. Copy `.env.example` to `.env` and set at least `POSTGRES_PASSWORD`, `REDIS_PASSWORD` and `JWT_SECRET_KEY`; compose refuses to start without the first two, and the API refuses to start outside development with weak values.

```bash
docker compose up --build -d
```

Check logs:
```bash
docker compose logs -f backend
```

Postgres and Redis are not published on the host in `docker-compose.yml`; Redis requires a password. For local development, `make dev-services` adds `docker-compose.dev.yml`, which publishes both on `127.0.0.1` only.

Once running, access:
- **API Swagger Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check Endpoint:** [http://localhost:8000/health](http://localhost:8000/health)

---

## 🗄️ Database Setup & Migrations

If running locally without Docker:
1. Ensure PostgreSQL is running on port 5432 with `vector` extension available:
   ```sql
   CREATE DATABASE dental_agent_db;
   \c dental_agent_db;
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
2. Run Alembic migrations:
   ```bash
   source .venv/bin/activate
   alembic upgrade head
   ```

---

## 🧪 Running Tests

Unit tests run fully offline: `pytest-socket` blocks network access, a 60s timeout applies to every test, and `HF_HUB_OFFLINE=1` stops model downloads. Integration tests need real services and are skipped unless you pass `--integration`:

```bash
source .venv/bin/activate
pytest -v -m "not integration"            # unit tests, no network

make dev-services                         # Postgres+pgvector and Redis on 127.0.0.1
alembic upgrade head
REDIS_URL="redis://:$REDIS_PASSWORD@localhost:6379/0" \
  pytest -v -m integration --integration
```

CI (`.github/workflows/ci.yml`) runs lint and type checks, the unit tests with a coverage floor, and the integration tests against Postgres+pgvector and Redis service containers.

---

## 📚 API Endpoints Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Application, database, pgvector, LLM and model status |
| `GET` | `/live` | Liveness probe: the process is up (checks nothing else) |
| `GET` | `/metrics` | Prometheus metrics (latency, LLM fallbacks/tokens/cost, retrieval hit rate, answer outcomes); internal only |
| `GET` | `/ready` | Readiness probe: database, Redis, models, agent graph and checkpointer; 503 with per-check detail if any fails |
| `POST` | `/api/v1/auth/register` | Register a new dental student account |
| `POST` | `/api/v1/auth/login` | Authenticate: 15-minute access token in the body, refresh token in an httpOnly cookie |
| `POST` | `/api/v1/auth/refresh` | Rotate the refresh cookie and get a new access token |
| `POST` | `/api/v1/auth/logout` | End this session (burns the refresh token) |
| `POST` | `/api/v1/auth/logout-all` | Revoke every session for the current user |
| `GET` | `/api/v1/auth/me` | Fetch authenticated student profile |
| `POST` | `/api/v1/conversations` | Create a new study session thread |
| `GET` | `/api/v1/conversations` | List conversation threads for current student |
| `GET` | `/api/v1/conversations/{id}/messages` | Retrieve message history of a conversation |
| `POST` | `/api/v1/chat` | Send student query (supports text, PDF grounding, and SSE streaming). Every turn runs memory → planner → validator → orchestrator → aggregator; see "Chat streaming events" |
| `POST` | `/api/v1/documents/upload` | Upload a PDF (streamed, validated, per-user quota); re-uploading a failed one retries it |
| `POST` | `/api/v1/documents/{id}/retry` | Retry ingestion of a failed or stuck document |
| `GET` | `/api/v1/documents` | List uploaded textbooks and processing status |
| `DELETE` | `/api/v1/documents/{id}` | Delete document, its chunk vectors and the stored file |
| `POST` | `/api/v1/study/quiz` | Generate dental examination MCQs with rationales |
| `POST` | `/api/v1/study/flashcards` | Generate active-recall flashcards on a dental topic |
| `GET` | `/api/v1/study/cards` | Retrieve saved flashcards and quiz questions |

---

## 📋 Example API Requests

### 1. Register a Student
```bash
curl -X POST "http://localhost:8000/api/v1/auth/register" \
  -H "Content-Type: application/json" \
  -d '{
    "email": "dentist.alex@dental.edu",
    "password": "SecurePassword123!",
    "full_name": "Alex Mercer",
    "academic_level": "BDS Final Year"
  }'
```

### 2. Conversational Chat
```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <YOUR_JWT_TOKEN>" \
  -d '{
    "message": "Explain the difference in nerve fiber involvement between reversible and irreversible pulpitis.",
    "stream": false
  }'
```

### Chat streaming events

With `"stream": true` the response is `text/event-stream`:

| Event | Payload | When |
|-------|---------|------|
| `message_start` | `conversation_id` | first |
| `status` | `node`, `message` | each graph node finishes (`memory_retrieval`, `planner`, `plan_validator`, `orchestrator`, `result_aggregator`) |
| `status` | `status` (`task_started`/`task_finished`), `task_id`, `worker`, `message` | each planned task |
| `token` | `token`, `provider`, `model` | answer text as it is written |
| `citation` | `citations` | after the answer |
| `message_end` | `answer`, `provider`, `model`, `latency_ms`, `citations` | last; `answer` is the final, grounded text |
| `error` | `error`, `request_id` | on failure (generic message) |

### 3. Generate Board Exam MCQs
```bash
curl -X POST "http://localhost:8000/api/v1/study/quiz" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <YOUR_JWT_TOKEN>" \
  -d '{
    "topic": "Local Anesthetic Pharmacology & Toxicity",
    "num_questions": 3,
    "difficulty": "medium"
  }'
```

---

## ⚠️ Educational Disclaimer
The Dental AI Study & Research Assistant is strictly an educational tool designed for dental student instruction, revision, and academic literature discovery. It does **NOT** provide validated real-time clinical decision support or replace the licensed professional judgment of a qualified dentist.
