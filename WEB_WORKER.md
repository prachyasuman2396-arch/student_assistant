# Web Worker (`app/research/web/`)

Peer worker under the Deterministic Orchestrator for fetching, validating, compressing, and corroborating general-web dental/medical guidelines, FDA/ADA pages, drug labels, and recent news.

## Architecture

```
PlannerAgent ("web" + optional parallel "research"/"rag")
   │
   ▼
WebWorker (app/research/web/worker.py)
   ├─► 1. Daily Per-User Cap Check (WEB_WORKER_PER_USER_DAILY_CAP, HTTP 429)
   ├─► 2. WebQueryPlanner (2-4 focused sub-queries via app/llm/router.py)
   │   (steps 3-7 run concurrently per sub-query and per URL, under WEB_WORKER_TIME_BUDGET_S;
   │    when the budget runs out the finished cards are returned and fetch_summary.timed_out is set)
   ├─► 3. SearchProvider (Tavily / Brave / Serper, config-selectable; a failing search is recorded, not fatal)
   ├─► 4. WebCache: card cache in Postgres (same sub-query, then cosine > 0.9), URL/rejection cache in Redis
   ├─► 5. WebFetcher (SSRF Guard -> robots.txt 24h -> one fetch per domain, WEB_WORKER_MAX_CONCURRENT_FETCHES
   │      per process -> 10MB cap -> Playwright fallback; a redirect to another host repeats the SSRF check,
   │      robots.txt and the domain limit for that host)
   ├─► 6. WebValidator (7-layer pipeline)
   ├─► 7. WebCompressor (LLM JSON EvidenceCards <=3/source, <=10/invocation, <=6k input tokens;
   │      a card whose supporting_quote is not on the page is dropped)
   ├─► 8. WebCorroborator (BGE-M3 cosine > 0.85 across >= 2 distinct domains)
   └─► 9. WebCache.store_cards -> PostgreSQL + pgvector (`web_evidence_cards`, user_id scoped)
   │
   ▼
TutorWorker (<untrusted_data> fencing + inline citations)
   │
   ▼
ResultAggregator -> citations["web_sources"] (grounding check: cited URLs must be retrieved sources)
   + background MemoryUpdate after the response (`web_research_performed` episode)
```

## 7-Layer Validation Pipeline (`WebValidator`)

1. **Syntactic**: charset normalization, then a tolerant (browser-like) HTML5 parse; only input with no HTML body is rejected. (A strict parser used to reject every page with `<main>`, `<article>`, `<nav>`, ...)
2. **Extraction**: `trafilatura` main-content extraction; under 1 KB of main content (error pages, JS app shells) is rejected at this layer.
3. **Credibility (`0..10`)**: `app/research/web/allowlists.yaml` + TLD rules (`.gov`/`.edu` bonus, domain age via RDAP, HONcode/publisher whitelist) + blocklist rejection.
4. **Relevance**: `BgeM3Embedder` cosine similarity `>= 0.55` against the sub-query.
5. **Freshness**: `published_at <= 18 months` for `news` and `guideline` content types.
6. **Sanitization**: Reuses `app/prompts/sanitizer.py` to flag obvious prompt-injection payloads and logs `WEB_SECURITY_EVENTS`. This is defense in depth; the actual defense is fencing (below).
7. **PII/PHI Scrub**: Redacts emails, phone numbers, SSNs, and MRNs; rejects pages exceeding 3 PII hits.

## Security Model

- **SSRF Guard (`app/core/safe_http.py`, wrapped by `resolve_and_validate_url`)**: https on port 443 only, no credentials or non-canonical numeric hosts; DNS is resolved once and every answer must be globally routable (blocks RFC1918, loopback, link-local such as `169.254.169.254`, unique-local, CGNAT, multicast, and IPv4 embedded in IPv6 forms such as mapped, 6to4, Teredo and NAT64). The connection is pinned to the validated IP with the real SNI/Host, and every redirect hop is re-validated. The same client serves robots.txt and MCP `fetch_web_page`; Playwright (off by default, `WEB_WORKER_PLAYWRIGHT_ENABLED`) routes every sub-request through the guard and blocks service workers.
- **Robots & Rate Limiting**: Honors `robots.txt` (24h cached, in Redis and per process) for the requested host and for any host a redirect leads to, and allows one page fetch per domain at a time (strongly referenced `asyncio.Semaphore(1)`) plus a per-process cap.
- **Prompt Injection Fencing**: page text (compressor) and web evidence (tutor) are placed in `<untrusted_data>` blocks with a per-block random nonce (`app/prompts/fencing.py`), under a system-prompt instruction hierarchy; single-source claims are flagged as `single-source, unverified`.
- **Daily caps** (`WEB_WORKER_PER_USER_DAILY_CAP`) are counted in Redis, shared across workers, and fail closed if Redis is down.
- **Multi-Tenant Isolation**: Every `web_evidence_cards` row and pgvector similarity lookup is strictly scoped by `user_id`.

## Credibility Rubric (`0..10`)

| Tier | Score | Examples |
|---|---|---|
| Tier 1 (Authoritative) | `8.5 – 10.0` | `ada.org`, `fda.gov`, `cdc.gov`, `nih.gov`, `who.int`, `cochranelibrary.com`, `dailymed.nlm.nih.gov` |
| Tier 2 (Peer-Reviewed / Academic) | `7.0 – 8.4` | `.edu` dental schools, `pubmed.ncbi.nlm.nih.gov`, `aae.org`, `perio.org`, `aapd.org` |
| Tier 3 (General Reference) | `4.5 – 6.9` | `wikipedia.org`, reputable medical news |
| Blocked / Unreliable | `0.0` (Rejected) | Known misinformation domains in `allowlists.yaml` blocklist |

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `WEB_WORKER_SEARCH_PROVIDER` | `tavily` | `tavily`, `brave`, or `serper` |
| `BRAVE_SEARCH_API_KEY` | `""` | Brave Search API key |
| `SERPER_API_KEY` | `""` | Serper API key |
| `WEB_WORKER_PER_USER_DAILY_CAP` | `50` | Max invocations per user per UTC day |
| `WEB_WORKER_MAX_CONCURRENT_FETCHES` | `6` | Page fetches in flight per process (plus one per domain) |
| `WEB_WORKER_TIME_BUDGET_S` | `40` | Budget for one invocation; partial results after that (keep below the 60 s task timeout) |
| `WEB_WORKER_MAX_URLS_PER_INVOCATION` | `6` | Max URLs fetched per run |
| `WEB_WORKER_MAX_CARDS_PER_INVOCATION` | `10` | Max EvidenceCards returned per run |
| `WEB_WORKER_MAX_CARDS_PER_SOURCE` | `3` | Max EvidenceCards extracted per page |
| `WEB_WORKER_MAX_INPUT_TOKENS` | `6000` | Input token cap sent to compressor LLM |
| `WEB_WORKER_PLAYWRIGHT_MAX_PER_INVOCATION` | `1` | Max JS SPA fallbacks per run |
| `WEB_WORKER_MIN_PAGE_BYTES` | `1024` | Minimum raw HTML size |
| `WEB_CACHE_TTL_NEWS_S` | `3600` | Redis URL cache TTL for news |
| `WEB_CACHE_TTL_GUIDELINE_S` | `604800` | Redis URL cache TTL for guidelines |
| `WEB_CACHE_TTL_FOUNDATIONAL_S` | `2592000` | Redis URL cache TTL for foundational pages |
| `SUPPORT_EMAIL` | `support@dental-agent.local` | User-Agent contact string |

## Incident Runbooks

1. **SSRF / Prompt-Injection Alert Spike**: Inspect `GET /api/v1/web_research/security/events` (admin). Check `WEB_METRICS.ssrf_blocks` and `injection_blocks`. Add offending domains to `app/research/web/allowlists.yaml` blocklist.
2. **Search Provider Outage / Quota Exhaustion**: Switch `WEB_WORKER_SEARCH_PROVIDER` between `tavily`, `brave`, and `serper` in `.env` and restart workers; cached URLs/cards in Redis + pgvector continue serving hits.
3. **High Compressor Schema Failures**: Verify Groq/Gemini health in `app/llm/router.py` and confirm `WEB_WORKER_MAX_INPUT_TOKENS <= 6000`. Inspect `WEB_METRICS.compression_failures`.
