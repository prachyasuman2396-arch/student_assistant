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
- `app/graph/checkpoint.py:20`: calls `.setup()` on the async context manager returned by
  `AsyncPostgresSaver.from_conn_string`, so it always falls back to `MemorySaver`. Owner: **Phase 2.4**.
- `app/rag/embeddings.py:168`: reads `EmbedContentResponse.embedding`; the google-genai SDK exposes
  `.embeddings`. The Gemini embedding path likely always raises. Owner: **Phase 3.7** (single embedding config).
- `app/llm/router.py:267,297`: iterates `async for` over a coroutine (streaming path). Verify against the real
  client signatures. Owner: **Phase 2.1** (streaming through the graph).
- `app/llm/groq_client.py:52`, `app/llm/gemini_client.py:53`: functions can fall off the end and return `None`.
  Owner: **Phase 2.9** (router / provider health).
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
