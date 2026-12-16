# Migration Notes

## Evaluation (Phase 8)

- `evaluation/run_eval.py --dataset ...` and its keyword datasets are gone (the offline mode was
  tautological: every score was 1.0). Use `make eval` / `eval-record` / `eval-live`; see
  `evaluation/README.md`.
- The CI cassette (`evaluation/cassettes/ci.json`) is recorded from live models and committed.
  **Re-record it (`make eval-record`, needs `GROQ_API_KEY`) whenever prompts, the planner or
  workers change**: the PR gate fails on any prompt it has no recording for.
- Nightly/release eval needs repository secrets `GROQ_API_KEY` (and `GEMINI_API_KEY`), and the
  optional repository variable `LLM_PRICING_JSON` for cost.
- `chat_answers_total{outcome}` was wrong before this release: answers without citations were all
  counted as `failed` (fixed). Dashboards built on it should be rebased.

### Behaviour changes from the first live evaluation runs
- Groq `gpt-oss` calls send `reasoning_effort` (`GROQ_REASONING_EFFORT`, low) and get
  `GROQ_REASONING_TOKEN_HEADROOM` (1024) extra completion tokens; real JSON schemas are sent as Groq
  structured outputs.
- Every LLM call (and stream chunk) is bounded by the provider timeout in the router and falls back
  on timeout; `GEMINI_TIMEOUT_SECONDS` default is now 30 (was 60, and was never applied).
- The planner is told which documents the student has; the fallback plan retrieves when they have any.
- Citations written as `【file, p.N】` are normalised to `[file, p.N]` and grounding-checked.
- "Make N MCQs/flashcards from my notes": exactly the requested count, only facts from the notes, and
  no extra synthesized explanation.

## Production deployment and operations (Phase 7)

Apply migration `013_mcp_audit_logs`.

### Images and server
- Three image targets: `api` (gunicorn + uvicorn workers; no Chromium, no docling), `worker`
  (Celery; adds docling) and `api-browser` (adds Playwright/Chromium; only if
  `WEB_WORKER_PLAYWRIGHT_ENABLED=true`). Compose builds `api` and `worker`.
- Containers run as the non-root user `app` (uid 10001) under `tini`; the base image is pinned by
  digest. Torch is the CPU build (no CUDA libraries): `api` image 2.9 GB, `worker` 3.3 GB (the
  default CUDA torch made the API image 10.8 GB).
- The API runs `gunicorn -c gunicorn.conf.py` (`WEB_CONCURRENCY` workers, default 2; each loads
  the models: about 3.7 GB RSS per worker, measured). SIGTERM drains in-flight requests for `GRACEFUL_TIMEOUT` (30 s).
- Model weights live on the `models` volume (`HF_HOME=/models`), not in the image.
- Requirements are split: `requirements.txt` (API and workers), `requirements-ingest.txt`
  (docling), `requirements-browser.txt` (Playwright); `make lock` compiles all three against the
  core lock. `fastembed` and `rank-bm25` (unused) are removed.

### Probes, logs, traces, metrics
- `GET /live` (liveness, checks nothing) and `GET /ready` (database, Redis, models, graph runtime,
  checkpointer; 503 with per-check detail). Point orchestrator probes at these; `/health` remains.
- Logs are JSON lines by default (`LOG_FORMAT=json|text`) with `request_id`, `user` (a keyed hash,
  never the id), `trace_id`, `span_id`.
- OpenTelemetry spans for requests, graph nodes, worker tasks and LLM calls; set
  `OTEL_EXPORTER_OTLP_ENDPOINT` (e.g. `http://otel-collector:4318/v1/traces`) to export.
- Prometheus metrics at `GET /metrics`. Restrict it to your internal network at the proxy.
- Cost metrics need prices: `LLM_PRICING_JSON='{"model-id": [usd_per_1M_input, usd_per_1M_output]}'`.
  It is empty by default (unpriced models report tokens and a cost of 0).

### Behavior
- A streaming chat whose client disconnects is cancelled (no assistant message, no memory update).
- MCP audit logs are stored in the database (`mcp_audit_logs`); the in-memory buffer is gone.
- **LLM model defaults changed** (the old ones were preview-only or retired):
  `GROQ_MODEL=openai/gpt-oss-120b`, `GROQ_FAST_MODEL=openai/gpt-oss-20b`,
  `GEMINI_MODEL=gemini-3.8-flash`, `GEMINI_FLASH_MODEL=gemini-3.5-flash-lite`,
  `GEMINI_VISION_MODEL=gemini-3.8-flash`. Startup checks them against each provider when a key is
  set; **production refuses to start if a configured model is not offered**.

## Ingestion and workers (Phase 6)

Apply migration `012_document_ingestion_attempts`.

### Deployment
- **Migrations are a compose service now**: `migrate` runs `alembic upgrade head` once; the API,
  workers and beat start only after it completes successfully. The API no longer runs
  `CREATE EXTENSION` at startup. Outside compose, run `alembic upgrade head` as a release step.
- Celery workers keep one event loop and one database engine per process
  (`WORKER_DB_POOL_SIZE`, default 2 connections per process).
- Beat now also sends `reconcile_stuck_documents` (every 10 minutes) to the ingestion queue.

### API
- New: `POST /api/v1/documents/{id}/retry` (failed documents, or queued/processing for longer
  than `DOC_STUCK_TTL_MINUTES`; 409 otherwise).
- Re-uploading a file whose document failed re-queues that document (same id) instead of
  returning the failed record. Previously the dedup ignored failed documents and created a
  duplicate.
- Uploads beyond `USER_STORAGE_QUOTA_MB` (500) or `USER_MAX_DOCUMENTS` (200) are refused with
  403. An empty upload is a 400.
- Between ingestion retries a document shows `queued`; only the final failure shows `failed`
  (`last_error.dead_lettered` is true when retries ran out).

### Behavior
- Ingestion is idempotent: chunk ids are deterministic and a re-run replaces the document's
  chunks in one transaction (no duplicates).
- Uploads are streamed to disk (never fully in memory) and validated before queueing.
- Deleting a document removes its rows first, then the stored file.

### Settings
`WORKER_DB_POOL_SIZE` (2), `DOC_STUCK_TTL_MINUTES` (30), `DOC_MAX_RECOVERY_ATTEMPTS` (3),
`INGESTION_MAX_RETRIES` (3), `USER_STORAGE_QUOTA_MB` (500), `USER_MAX_DOCUMENTS` (200).

## Memory (Phase 5): one memory model

Apply migration `011_retire_legacy_memory`. Then run `embed_missing` once (beat also runs it
hourly) so backfilled memories get vectors:
`celery -A app.workers.celery_app call app.workers.tasks.consolidation_job_task --args='["embed_missing"]'`.

### Deprecation
- `long_term_memories` and `episodic_memories` are **deprecated**: no longer read or written,
  backfilled into `semantic_memories` / `episodic_events`, and marked with a table comment. They
  will be dropped in the next release after this one (no earlier than 2027-03-01), following the
  snapshot steps in "Cutover & Rollback" below. "Delete my data" already deletes their rows.
- `MEMORY_DUAL_WRITE` is removed (it was never read).

### Deployment
- Two new compose services: `celery_beat` (run exactly one) and `celery_consolidation` (worker
  for the new `consolidation` queue). Consolidation no longer runs on the ingestion queue.

### API
- `/api/v1/memories` now serves normalized semantic memories. Response shape is unchanged
  (`topic` is the memory summary, `importance` is derived from confidence). Old type names
  (`study_goal`, `saved_topic`, `revision_topic`) are still accepted on create.
- New: `PATCH /memories/{id}`, `GET /memories/{tier}`, `DELETE /memories/{tier}/{id}`,
  `DELETE /memories?confirm=delete-all-my-memories`.
- **Deletes are permanent** (they used to deactivate in `/memory/*`); `/memory/semantic/{id}` and
  `/memory/procedural/{id}` DELETE are kept as aliases.
- Study: `POST /study/quizzes/{quiz_set_id}/attempts`, `POST /study/attempts/{id}/submit`,
  `POST /study/flashcards/{id}/reviews`. Generated quiz questions and flashcards now include
  `id` (and `quiz_set_id`) so they can be answered. Generating a quiz is no longer logged as
  `quiz_completed`.

### Behavior
- Durable facts are found by a small classifier call (first-person messages only), not trigger
  phrases; they start at confidence 0.6 and consolidation confirms or decays them.
- Memory retrieval uses vectors and the reranker; unrelated memories are no longer injected.
- Retention: episodic events are deleted after `EPISODIC_EVENT_RETENTION_DAYS` (365), archived
  memories after `MEMORY_ARCHIVE_RETENTION_DAYS` (730).
- Memory retrieval failures degrade to "no memory" with an error log, as before, but are now
  logged at error level.

### Code
- Removed `MemoryRepository`, `EpisodicRepository`; use `MemoryService` (session factory),
  `NormalizedMemoryUpdater`, `app.memory.admin`.
- `DentalGraphNodes` no longer takes `profile_repo_factory` / `memory_repo_factory` /
  `episodic_repo_factory`; pass `memory_service=MemoryService(router, session_factory=...)`.
- Celery tasks use `app.db.session.task_sessionmaker()` (per-task engine).

## Web research worker (Phase 4): behavior changes

No migration.

- **Web research now actually returns evidence**: the validator accepted almost no real page
  (strict HTML parsing rejected HTML5), so expect web citations, LLM compression calls and
  search API usage where there were none before.
- **The worker now persists**: evidence cards are written to `web_evidence_cards` and page,
  rejection and robots.txt caches go to Redis (`REDIS_URL`). Size Redis accordingly (see
  follow-ups on cached page size).
- Rejection layers: thin pages are now reported as `extraction` (was `syntactic`); new layers
  `search` and `processing` record a failed search or URL without failing the task.
- `FetchSummary.timed_out` is set when `WEB_WORKER_TIME_BUDGET_S` (40 s) runs out; the result is
  partial rather than a failed task.
- Evidence cards whose `supporting_quote` is not on the source page are dropped.
- New settings: `WEB_WORKER_MAX_CONCURRENT_FETCHES` (6), `WEB_WORKER_TIME_BUDGET_S` (40).

### Code
- `SafeHttpClient.get(..., follow_cross_host=False)` raises `CrossHostRedirect` instead of
  following a redirect to another host.
- `WebCache(session_factory=...)` and `WebWorker(session_factory=..., redis_client=...)`;
  `DentalGraphNodes(web_worker=...)`; `build_runtime(..., redis_client=...)`.
- `cosine_similarity` moved to `app.core.vectors` (still importable from the consolidation jobs).

## Retrieval and models (Phase 3): breaking and behavior changes

Apply migration `010_single_embedding_config` (`alembic upgrade head`). It drops the unused
384-dim columns `document_chunks.embedding` and `episodic_memories.embedding`, adds
`document_chunks.embedding_model` / `embedding_dim` and `documents.embedding_dimension`, and
backfills existing chunks from `documents.embedding_model`.

**Re-ingest documents uploaded while the models were not installed.** The old embedder
silently fell back to hash vectors but still recorded `BAAI/bge-m3`, so such documents have
meaningless vectors that the backfill cannot detect. They retrieve poorly (not wrongly).

### Deployment
- Run `make models` (or bake the Hugging Face cache into the image) before starting the API and
  the Celery worker: about 4.3 GB of weights. Startup loads both models (~15 s on a laptop CPU);
  in production a missing or broken model stops startup.
- Use `GET /ready` as the readiness probe (503 until models and the agent graph are loaded).
  `/health` no longer has an `embedding` key; see `models`.

### Configuration
- Removed: `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL_NAME`, `EMBEDDING_DIMENSION` (fastembed path).
- New: `EMBED_BACKEND` (`model`|`hash`), `RERANK_BACKEND` (`model`|`lexical`) — the test
  backends are refused in production; `RERANK_MIN_SCORE` (0.01); `MODEL_MAX_THREADS` (2).
- `EMBED_USE_ONNX` now defaults to `false` (the ONNX weights are not downloaded).

### Behavior
- Retrieval returns **no evidence** when no passage clears the reranker threshold (previously the
  top candidate was always returned). Answers then carry the "not source-backed" note.
- Retrieval **errors now fail the RAG task** (the student sees "couldn't finish searching your
  documents") instead of silently returning no passages.
- Retrieval raises `EmbeddingModelMismatchError` if the user's chunks were embedded with another
  model; re-embed after changing `EMBED_MODEL`.
- Full-text search matches any keyword (OR), so it now returns candidates for natural questions.
- The MCP `search_documents` tool now actually searches (it read the never-populated legacy column).

### Code
- Removed: `app/rag/embeddings.py`, `app/rag/hybrid.py` (`HybridRetriever`),
  `PgVectorRetriever`, `app/documents/service.py`, `compute_sparse_dot_product`.
- Use `app.rag.models.get_embedder()` / `get_reranker()`; never construct models per request.
- `HybridRAGRetriever(session=...)` or `HybridRAGRetriever(session_factory=...)` (exactly one).
- `BgeM3Embedder.encode_query` is synchronous; from async code use `aembed_query`.
  `WebCorroborator.corroborate` is now `async`.
- `EpisodicRepository.add_episode` no longer takes `embedding`.

## Agent graph (Phase 2): breaking and behavior changes

No database migration. On first start the app creates LangGraph's checkpoint tables
(`AsyncPostgresSaver.setup()`); the database user needs `CREATE` on its schema.

### API
- **Streaming chat now runs the full graph** (memory → planner → plan validator → orchestrator →
  aggregator). SSE events are unchanged in name: `message_start`, `status`, `token`, `citation`,
  `message_end`, `error`. New fields: `status` events carry `node` (graph node) or
  `task_id`/`worker` (task progress, `status` = `task_started`/`task_finished`).
  **`message_end.answer` is authoritative**: the aggregator can append notes or remove
  unverifiable citations after tokens were streamed (the bundled UI already replaces the text).
- Streaming and non-streaming return the same answer for the same input.
- **`document_id` must belong to the caller**: 404 otherwise (guests cannot use documents).
- `provider`/`model` are the real provider and model that wrote the answer (previously always
  `"groq"` / `"multi-agent-orchestrated"`), or `null` if no model ran.
- Answers may contain `[unverified citation removed]` where a citation did not match retrieved evidence.
- Chat returns **503** ("starting up") if the graph runtime is not initialized.
- Guests: a `conversation_id` that does not start with `guest-` is replaced with a new guest id.
- Long-term memory is updated **after** the response (background task), so a memory written in
  one turn may not be visible to a request that starts before that task finishes.

### Configuration (new, all optional)
- `AGENT_REQUEST_DEADLINE_SECONDS` (90): wall-clock budget for all tasks in one turn.
- `HISTORY_TOKEN_BUDGET` (1500): conversation history given to the planner and workers.
- `LLM_BREAKER_FAILURE_THRESHOLD` (3), `LLM_BREAKER_COOLDOWN_SECONDS` (30): provider circuit breaker.
- `CHECKPOINT_POOL_SIZE` (10), `CHECKPOINT_CONNECT_TIMEOUT_SECONDS` (10): checkpointer pool.
- **Production refuses to start** if the Postgres checkpointer cannot be set up.

### Code
- `app/graph/checkpoint.py` (`get_checkpointer`) is removed; use `app.graph.runtime`
  (`graph_runtime()`, `get_runtime`, `db_scope()`).
- The `memory_update` node is gone from the planner graph; call `DentalGraphNodes.update_memories`.
- `ResultAggregator(router=...)`; `aggregate()` is now `async` and returns `provider`/`model`.
- `PlannerAgent.generate_plan(history_context=...)` replaces the ignored `conversation_history`.
- `BaseLLMClient.generate(..., json_schema=None)`; `stream_generate` is a plain method returning an
  async iterator (implementations stay async generators).
- `LLMRouter(breaker=...)`; `record_failure(provider, error=None)` (client errors do not count).
  `_provider_health` is now a read-only view of the breaker.
- `Task.max_retries` defaults to 1 (was 2); retries happen only when `TaskResult.retryable` is true.
- `Orchestrator.execute_plan(plan, context, deadline_seconds=None, on_event=None)`.

## Security hardening (Phase 1): breaking and behavior changes

Apply migration `009_user_token_version` (`alembic upgrade head`) before deploying.

### API
- **Chat requires login.** `POST /api/v1/chat` (stream and non-stream) returns 401 without a valid
  access token. Guest chat exists only when `GUEST_CHAT_ENABLED=true`, with a per-IP hourly limit.
  An invalid or expired token is now 401 instead of silently falling back to guest.
- **Access tokens last 15 minutes** (was 24 hours) and carry `type` and `ver` claims. Tokens issued
  before this release are rejected: every user signs in once after the upgrade.
- **New endpoints:** `POST /api/v1/auth/refresh` (uses the `sa_refresh` httpOnly cookie, rotates it;
  each refresh token is single-use and replaying one revokes all of that user's sessions),
  `POST /api/v1/auth/logout`, `POST /api/v1/auth/logout-all`.
  Login and register responses gain `expires_in` and set the refresh cookie; the body is otherwise unchanged.
  Clients must send `credentials: "include"` on login, register, refresh and logout. The cookie is
  `SameSite=strict`, so the UI and API must be same-site (for example app.example.com and api.example.com).
- **Rate limits** return 429 with `Retry-After` on chat, study, MCP, web research, uploads,
  consolidation and auth. If Redis is unreachable these endpoints return 503 (fail closed).
- **Login lockout:** after `LOGIN_MAX_FAILURES` failures an account is locked for
  `LOGIN_LOCKOUT_MINUTES` (429, same message for unknown email and wrong password).
- **Password policy on register:** 12 to 72 bytes, not a common password, at least 5 distinct
  characters, must not contain the email name. Existing passwords keep working.
- **Uploads:** encrypted, unreadable or longer than `MAX_UPLOAD_PAGES` PDFs are refused (400/413).
- **Errors:** 500 responses are `{"detail": "...", "request_id": "..."}`; the SSE `error` event
  carries `request_id`; every response has an `X-Request-ID` header. Internal error text is no
  longer returned (chat, documents, aggregator failures, MCP tool failures, health).
- **MCP / memories:** `POST /api/v1/memories` returns 422 for unknown types, over-long content,
  links, or instruction-like text. MCP SSRF refusals are 403 `Security Policy Violation: ...`.
- Sizes chosen by the LLM or the client (MCQ/flashcard counts, `top_k`, `max_results`, sub-queries,
  study-plan weeks/hours) are clamped to server maximums instead of honored.

### Configuration
- Startup fails outside `ENVIRONMENT` in {development, dev, local, test} when: `JWT_SECRET_KEY`
  is a default or shorter than 32 bytes; a database password is a default or shorter than 16
  characters; `REDIS_URL` / `CELERY_*` have no password.
- `CORS_ORIGINS` must list explicit origins: `*` refuses startup.
- `S3_ENDPOINT_URL` / `S3_BUCKET` refuse startup: the unauthenticated object-storage PUT was removed
  (and never worked with the worker). Uploads use `UPLOAD_STORAGE_DIR`, shared by API and worker.
- `DEBUG` defaults to false. `WEB_WORKER_PLAYWRIGHT_ENABLED` defaults to false.
- New settings (see `.env.example`): `REDIS_URL`, `TRUST_PROXY_HEADERS`, `GUEST_CHAT_ENABLED`,
  `RATE_LIMIT_*`, `LOGIN_*`, `PASSWORD_MIN_LENGTH`, `LLM_MAX_*`, `USER_DAILY_TOKEN_BUDGET`, `MAX_*`,
  `REFRESH_TOKEN_EXPIRE_DAYS`, `REFRESH_COOKIE_*`.

### Deployment
- `docker-compose.yml` needs `POSTGRES_PASSWORD` and `REDIS_PASSWORD` in `.env` and no longer
  publishes Postgres or Redis. The default DB user is now `student_app`; an existing volume keeps
  the user it was created with, so set `POSTGRES_USER=postgres` (and its current password) when
  reusing old data. Use `make dev-services` for loopback ports in development.
- Uploads moved from the `./uploads` bind mount to the `uploads` named volume. Copy existing files
  into it, or keep the bind mount, before deploying, or queued documents will not be found.

### Code
- `app.mcp.security.validate_url_safe` was removed; use `app.core.safe_http.SafeHttpClient` /
  `check_url`. All outbound fetches go through `SafeHttpClient` (https on 443 only, DNS pinned,
  redirects re-validated).
- `get_optional_current_user` no longer reads `app.dependency_overrides`; tests override
  `get_chat_user` instead.
- `app.graph` and `app.memory` export their names lazily (PEP 562); `from app.graph import X` still works.

## Memory subsystem (dual-write → cutover)

## Phase 1: Schema Creation (Completed — `006_normalized_memory_schema`)
- Added normalized identity (`academic_levels`, `institutions`, `user_profiles`), study artifacts (`flashcards`, `flashcard_reviews`, `quiz_*`), citations (`message_citations`), and 4-tier memory tables (`semantic_memories`, `episodic_events`, `procedural_memories`, `consolidation_jobs`).
- Kept legacy `long_term_memories` and `episodic_memories` tables and JSONB columns intact so no running code breaks.

## Phase 2: Idempotent Backfill (Completed — `007_backfill_normalized_memories`)
- Backfilled existing `long_term_memories` → `semantic_memories` and `episodic_memories` → `episodic_events` using `ON CONFLICT (id) DO NOTHING`.

## Phase 3: Dual-Write Phase (superseded)
- This was documented but never implemented: `MEMORY_DUAL_WRITE` was not read anywhere. The
  app wrote only the legacy tables. Phase 5 of the hardening plan replaced it with a cutover.

## Phase 4: Cutover & Rollback
0. Done in hardening Phase 5 (`011_retire_legacy_memory`): the app reads and writes only the
   normalized tables; see "Memory (Phase 5)" at the top. Steps below remain for the table drop.
1. ~~Set `MEMORY_DUAL_WRITE=false`~~ (the flag is removed).
2. Run a final cutover migration (`drop_memory_jsonb_columns`) dropping deprecated `users.full_name`, `users.academic_level`, `messages.citations`, and `long_term_memories` after taking a snapshot backup (`CREATE TABLE _backup_long_term_memories AS SELECT * FROM long_term_memories`).
3. Rollback restores deprecated columns from `_backup_long_term_memories` and re-enables `MEMORY_DUAL_WRITE=true`.
