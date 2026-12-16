# Follow-ups

Issues found while working on a phase that are out of that phase's scope.
Each entry names where it was found and which phase should own it.

## Found in Phase 0

### Known failing tests (tracked as strict xfail)
- ~~HTML5 rejection in the web validator~~ fixed in Phase 4.1; the markers are gone and no test is xfail.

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

## Found in Phase 3

- **Parent/child context expansion was lost** with the legacy `HybridRetriever` (it fetched the
  parent chunk of a matched table/sub-chunk). `HybridRAGRetriever` never did this. Port it if
  split tables lose context. Owner: **Phase 4** (ingestion/retrieval quality).
- **Stored BGE-M3 lexical weights (`sparse_values`) are unused at query time.** Either use them
  for rescoring or stop computing and storing them. Owner: **Phase 4**.
- **`procedural_memory_embeddings` and `episodic_event_embeddings` have no `embedding_model`
  column**, so memory search can only enforce model identity for semantic memories. Add the
  column (migration) and filter. Owner: **Phase 5** (memory).
- **The recall benchmark is small** (23 labeled queries, 26 passages, 6 unanswerable). It proves the
  pipeline works and calibrates the gate; it is not a quality evaluation. Grow it with real
  textbook excerpts and student questions. Owner: **Phase 8** (evaluation).
- **FlagEmbedding prints tqdm progress bars** on every encode call into the logs. Disable them.
  Owner: **Phase 9** (observability).
- **Celery workers load the models lazily** on the first ingestion task (no warm-up hook) and the
  container image does not contain the weights. Add a `worker_process_init` warm-up and bake the
  cache into the image. Owner: **Phase 7** (Docker / packaging).
- **Documents embedded by the old silent hash fallback** are indistinguishable from real ones.
  A one-off script could re-embed a sample and compare. Owner: **Phase 4**.
- **Retrieval is CPU-bound and serialized per model.** On a laptop CPU one search takes ~0.9 s
  (p95 2.7 s) and throughput is ~1 search/s: at 10 concurrent searches p95 latency is ~9.5 s
  (`evaluation/results/retrieval_benchmark.json`). Each model now runs one inference at a time
  because HF fast tokenizers are not thread-safe. Options: GPU, ONNX/int8 weights, request
  batching, a separate embedding/rerank service with several replicas, or reranking fewer than
  20 candidates. Owner: **Phase 7** (deployment sizing) with a decision on hardware.

## Found in Phase 4

- **Web evidence cards have no `embedding_model` column**, so the semantic card cache cannot
  refuse vectors from another model (Phase 3.3 covers document chunks only). Add the column
  and filter. Owner: **Phase 5** (with the memory tables).
- **The URL cache stores whole raw HTML pages in Redis** (up to `WEB_WORKER_MAX_FETCH_MB`, for up
  to 30 days for foundational pages). Store the extracted main content, or cap the cached size,
  and set a Redis `maxmemory` policy. Owner: **Phase 7**.
- **Robots.txt and the URL cache keep a per-process in-memory copy without a size bound**
  (`_local_robots_cache`, `_local_url_cache`). Use a bounded LRU. Owner: **Phase 9**.
- **The fixture pages are hand-written**, modelled on real layouts. Add a few recorded real pages
  (with permission / license checked) to catch extractor regressions on markup we did not think of.
  Owner: **Phase 8** (evaluation).
- **The domain semaphore is per process.** Several API replicas can each fetch the same domain at
  once. A Redis-based per-domain token bucket would make politeness global. Owner: **Phase 7**.
- **Real-network smoke test**: nothing runs the worker against live search and sites. Add an
  opt-in check (needs a search API key) for staging. Owner: **Phase 9**.

## Found in Phase 5

- **Drop the legacy memory tables** (`long_term_memories`, `episodic_memories`) and the other
  deprecated columns in migration 012, no earlier than 2027-03-01. Owner: **release after next**.
- **`episodic_event_embeddings` / `procedural_memory_embeddings` have no `embedding_model`
  column** (only semantic memories do), so model identity is not enforced for them. Owner: with 012.
- **The frontend has no "Remember this" button and no quiz-answering or flashcard-review UI.**
  The API exists (`POST /memories`, `/study/quizzes/.../attempts`, `/study/attempts/.../submit`,
  `/study/flashcards/.../reviews`); the chat UI still shows generated items as text.
  Owner: **frontend work** (not in the hardening plan's phases; Phase 6 is ingestion), which also
  needs a Node toolchain to build and type-check.
- **The memory classifier is an LLM call per first-person message** (small model, background).
  If cost matters, replace it with a local classifier trained on logged decisions. Owner: Phase 8.
- **Calibration is small**: the memory reranker threshold was set from 12 hand-written pairs.
  Add a labelled memory-relevance set to the evaluation suite. Owner: **eval follow-up** (Phase 8
  covers document RAG, not memory).
- **`episodic_to_semantic` and other consolidation jobs call the LLM per user**; the runner
  processes users sequentially. With many users, fan out per-user Celery tasks. Owner: Phase 7.
- **Account deletion**: "delete my data" covers memory; a full account deletion (conversations,
  documents, quiz history, uploads on disk) is not implemented. Owner: **Phase 9** (privacy).
- **Spaced repetition is a simple multiplier rule**, not FSRS; `retrievability` is not modelled.
  Owner: product decision.

## Found in Phase 6

- **Parent ids of split tables are not deterministic** (`parent_chunk_id` comes from the
  extractor's random id of the unsplit table, which is never stored). Chunk ids themselves are
  deterministic. Fix together with parent-context expansion. Owner: **Phase 4 follow-up**.
- **Quotas count stored PDFs only**, not vector or chunk storage, and are per user (no
  institution/tenant quota). Owner: product decision.
- **Malware scanning of uploads** (e.g. ClamAV) before parsing is not done; PyMuPDF parses
  untrusted PDFs in the worker. Consider sandboxing the extractor. Owner: **Phase 9** (security).
- **The DLQ is a queue plus a status update**; there is no operator view or replay tool for
  dead-lettered documents beyond the student's retry button. Owner: **Phase 9** (operations).
- **Orphaned upload files** from crashes between the file move and the database insert are not
  swept. Add a periodic sweep of files with no document row. Owner: **Phase 9**.

## Found in Phase 7

- **LLM prices are not configured** (`LLM_PRICING_JSON` is empty), so cost metrics read 0 until
  someone enters the contracted prices for the configured models. Owner: **ops / finance**.
- **Model IDs were chosen from the providers' public docs on 2026-12-16** (no API key here); the
  startup check is what guarantees them. Revisit when a provider announces deprecations.
  Owner: **ops** (subscribe to Groq and Gemini deprecation notices).
- **Celery workers export no Prometheus metrics** (only logs and spans). Add a metrics port or
  the Celery exporter for queue depth, task latency and failures. Owner: **Phase 9**.
- **No OTel collector or dashboards are shipped** in compose; spans and metrics need a backend
  (e.g. Tempo/Jaeger and Prometheus/Grafana) and alerts (readiness, fallback rate,
  evidence-limited rate, cost per turn). Owner: **Phase 9**.
- **Each gunicorn worker loads its own copy of the models** (about 3.7 GB RSS each, measured in the container). A separate
  embedding/rerank service would let the API scale workers cheaply (see the Phase 3 follow-up on
  retrieval throughput). Owner: deployment sizing.
- **/metrics is unauthenticated** by design (scrapers); it must not be exposed publicly.
  Owner: **deployment** (proxy rule).

## Found in Phase 8

- ~~CI cassette and baseline not recorded~~: recorded from live models on 2026-12-16 (commit
  "eval: record the CI cassette"). Re-record whenever prompts, planner or workers change.
- **Thresholds are initial guesses**, not calibrated against live runs. After the first nightly
  runs, set them from observed distributions (and keep the injection gate at 1.0).
  Owner: **eval owner**.
- **The corpus is small and synthetic** (28 pages, 17 cases). Add licensed textbook excerpts,
  real student questions, tables/figures (docling and vision paths are not exercised) and
  multi-turn cases. Owner: **eval owner**.
- **Research and web workers are not evaluated** (disabled: external services). Record HTTP
  fixtures for PubMed and web search to include them. Owner: **eval owner**.
- **The judge is a single model** (`EVAL_JUDGE_MODEL`); check its agreement with a few human
  grades before trusting small score changes. Owner: **eval owner**.


- **Gemini availability**: during the recordings gemini-3.8-flash returned 503 "high demand" for
  long stretches; calls now time out at 30 s and fall back to Groq, and the breaker then skips
  Gemini, but the first degraded calls still cost ~30 s each. Consider a shorter first-attempt
  timeout or hedged requests for interactive chat. Owner: **deployment sizing / provider choice**.
- **Two unit tests flaked once under load** (not reproduced in five reruns); the timing-bounded
  concurrency tests assert elapsed-time limits. Make them assert ordering instead. Owner: **Phase 9**.
- **The nightly full eval does not fit Groq's free tier.** `openai/gpt-oss-120b` is capped at 100
  requests/day per organization; one full run needs about that many, so on 2026-12-16 a full run
  scored 1 of 17 cases and errored 16 (now reported and gated as `cases.errored`, not a crash).
  Options: Groq Dev tier, run the judge on another model/provider, or run the full set weekly.
  Also, the Groq client retries a daily-limit 429 three times; it should give up immediately.
  Owner: **whoever owns the provider account**. Nightly thresholds stay uncalibrated until then.
- **Frontend checks need a Node toolchain** (not installed on the development machine): the
  Phase 8b frontend fix ('ready' documents) and its Vitest test were not run. CI should run
  `npm ci && npm test && npm run lint && npx tsc --noEmit` in `frontend/`. Owner: **frontend**.
- **Answering quizzes, reviewing flashcards and "remember this" still have no UI**, though the
  new frontend exists; the API endpoints are listed in MIGRATION_NOTES (Phase 5). Owner: **frontend**.

