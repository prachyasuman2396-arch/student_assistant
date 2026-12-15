# Follow-ups

Issues found while working on a phase that are out of that phase's scope.
Each entry names where it was found and which phase should own it.

## Found in Phase 0

### Known failing tests (tracked as strict xfail)
- **HTML5 rejection in the web validator** (`app/research/web/validator.py`, `etree.HTMLParser(recover=False)`).
  6 tests are marked `xfail(strict=True)` via `XFAIL_HTML5` in `tests/research/web/test_validator.py`
  and `tests/research/web/test_end_to_end.py`. Owner: **Phase 4.1**. Remove the markers when fixed
  (strict xfail makes the suite fail as soon as they start passing).

### Real bugs reported by mypy (modules are in the mypy ignore list in `pyproject.toml`)
- ~~`app/graph/checkpoint.py:20`~~ fixed in Phase 2.4 (module replaced by `app/graph/runtime.py`).
- `app/rag/embeddings.py:168`: reads `EmbedContentResponse.embedding`; the google-genai SDK exposes
  `.embeddings`. The Gemini embedding path likely always raises. Owner: **Phase 3.7** (single embedding config).
- ~~`app/llm/router.py` async-for over a coroutine; Groq/Gemini `generate` falling off the end~~ fixed in
  Phase 2; `app.graph.{nodes,routing,workflow}` and `app.llm.{router,groq_client,gemini_client}` are off the
  mypy ignore list.
- `app/memory/consolidation/jobs.py:784`: filters on `Base.user_id`, which does not exist on `Base`. Owner: **Phase 5.4**.
- The remaining errors in the ignore list are typing gaps (untyped ORM rows, lazily loaded models).
  Owner: **Phase 9** (empty the ignore list, `mypy --strict` on `app/graph`, `app/rag`, `app/llm`).

### Tooling
- Ruff is gated on `E9` and `F` only. Ruff 0.17's broader default set reports ~1,750 style findings.
  Owner: **Phase 9** (`ruff` + `pre-commit`).
- `pyproject.toml` `[project].dependencies` is a stale subset of `requirements.txt` (missing docling, celery,
  redis, playwright, ...). Decide on one source of truth. Owner: **Phase 7.3** (Docker / packaging).
- `evaluation/run_eval.py` offline mode is tautological; `eval.yml` still runs it but no longer runs tests.
  Owner: **Phase 8.1**.

## Found in Phase 1

- **Real object storage.** S3/MinIO support was removed rather than fixed: it used an unauthenticated
  PUT and the worker can only read local paths. If multi-host deployment needs it, add a boto3
  backend with signed requests and have the worker download to a temp file. Owner: **Phase 7**.
- **Containers run as root** and the image installs Chromium even though Playwright is now off by
  default. Owner: **Phase 7** (Docker / packaging).
- **Frontend was changed without being built or type-checked** (no Node on the dev machine):
  `frontend/src/services/api.ts` (in-memory token, refresh cookie) and `AppShell.tsx`. CI has no
  frontend job. Add `npm ci && npm run lint && npx tsc --noEmit && npm run build`. Owner: **Phase 9**.
- **CI Redis has no password**: GitHub service containers cannot pass `--requirepass`, so the
  "anonymous client refused" integration test skips in CI. Start Redis in a step instead if wanted.
  Owner: **Phase 9**.
- **Dead code with an unsafe path:** `app/documents/service.py` `DocumentService.ingest_pdf` is not
  called anywhere (its file name is now server-generated). Delete it. Owner: **Phase 9**.
- **Regex prompt sanitizer** (`app/prompts/sanitizer.py`, `app/research/service.py`,
  `app/mcp/security.py`) duplicates logic and is now defense in depth only. Consolidate. Owner: **Phase 9**.
- **Memory-poisoning heuristics** in `app/memory/validation.py` are deliberately narrow; add an
  adversarial eval set for memory writes. Owner: **Phase 8**.
- **Per-user daily token budget covers chat only.** Study, MCP and consolidation calls are bounded by
  the per-request budget and rate limits but not charged to the daily budget. Owner: **Phase 2.9**.

## Found in Phase 2

- **Study and MCP endpoints still build their own `LLMRouter` / `ResearchService` per call**
  (`app/api/v1/study.py`, `app/mcp/registry.py`, default arguments in `StudyService`, `MemoryService`,
  `QueryAnalyzer`, web planner/compressor). They do not share the circuit breaker. Inject
  `GraphRuntime.router` / `.research_service`. Owner: **Phase 3/5** (whichever touches them first).
- **Circuit breaker is per process.** Replicas learn about a provider outage independently. A shared
  (Redis) breaker is possible but needs care around fail-open. Owner: **Phase 7**.
- **Streamed tokens can repeat on retry.** If the final-writer task fails mid-stream with a retryable
  error, its retry streams again; `message_end.answer` is correct but the live text may show the
  partial attempt first. Emit a `reset` event before a retry, or buffer the final writer.
  Owner: **Phase 2 follow-up / Phase 6 (frontend)**.
- **Status events are emitted when a node finishes**, not when it starts (LangGraph `updates` mode).
  Task-level `task_started` events cover the long step. Owner: frontend polish.
- **Legacy graph and nodes remain** (`create_legacy_study_graph`, `classify_query`, `synthesize`, ...),
  used only by older tests. Delete them with those tests. Owner: **Phase 9**.
- **Grounding check is lexical**: it verifies that a cited source exists, not that it supports the
  sentence. A claim-level (NLI or LLM-judge) check belongs with the evaluation work. Owner: **Phase 8**.
- **Background memory updates run in-process** (Starlette background task) and are lost on restart.
  Move to Celery if losing a memory write on deploy matters. Owner: **Phase 5**.
- **Frontend shows status events by `message` only**; it could render per-task progress from
  `task_id`/`worker`. Owner: **Phase 6**.

