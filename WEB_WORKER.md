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
   ├─► 3. SearchProvider (Tavily / Brave / Serper, config-selectable)
   ├─► 4. WebCache URL/Rejection Lookup (Redis 24h rejection + content-type TTLs)
   ├─► 5. WebFetcher (SSRF Guard -> robots.txt 24h -> httpx 10MB cap -> Playwright fallback)
   ├─► 6. WebValidator (7-layer pipeline)
   ├─► 7. WebCompressor (LLM JSON EvidenceCards <=3/source, <=10/invocation, <=6k input tokens)
   ├─► 8. WebCorroborator (BGE-M3 cosine > 0.85 across >= 2 distinct domains)
   └─► 9. WebCache.store_cards -> PostgreSQL + pgvector (`web_evidence_cards`, user_id scoped)
   │
   ▼
TutorWorker (<untrusted_web_evidence> fencing + inline citations)
   │
   ▼
ResultAggregator -> citations["web_sources"] + MemoryUpdate (`web_research_performed` episode)
```

## 7-Layer Validation Pipeline (`WebValidator`)

1. **Syntactic**: HTTP 200, non-empty HTML, `>= 1 KB` (`WEB_WORKER_MIN_PAGE_BYTES`), charset normalization.
2. **Extraction**: `trafilatura` main-content extraction (stdlib fallback when unavailable), `>= 100` words.
3. **Credibility (`0..10`)**: `app/research/web/allowlists.yaml` + TLD rules (`.gov`/`.edu` bonus, domain age via RDAP, HONcode/publisher whitelist) + blocklist rejection.
4. **Relevance**: `BgeM3Embedder` cosine similarity `>= 0.55` against the sub-query.
5. **Freshness**: `published_at <= 18 months` for `news` and `guideline` content types.
6. **Sanitization**: Reuses `app/prompts/sanitizer.py` to detect and block prompt-injection payloads; logs `WEB_SECURITY_EVENTS`.
7. **PII/PHI Scrub**: Redacts emails, phone numbers, SSNs, and MRNs; rejects pages exceeding 3 PII hits.

## Security Model

- **SSRF Guard (`resolve_and_validate_url`)**: Enforces `https://` only, resolves DNS upfront, blocks RFC1918, loopback, link-local (`169.254.169.254`), unique-local, multicast, and unspecified IPs, pins resolved IP, and re-validates every manual redirect hop.
- **Robots & Rate Limiting**: Honors `robots.txt` (24h cached) and enforces per-domain `asyncio.Semaphore(1)` concurrency.
- **Prompt Injection Fencing**: `TutorWorker` wraps all web claims in `<untrusted_web_evidence>` tags and flags single-source claims as `single-source, unverified`.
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
