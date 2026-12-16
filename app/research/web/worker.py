import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.retry import is_retryable
from app.core.idempotency import claim
from app.core import limits
from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.core.rate_limit import CounterStore, get_counter_store
from app.graph.state import Task, TaskResult, TaskStatus
from app.graph.workers.base import BaseWorker
from app.llm.router import LLMRouter
from app.research.web.cache import WebCache
from app.research.web.compressor import WebCompressor
from app.research.web.corroborator import WebCorroborator
from app.research.web.fetcher import FetchRejectedError, RobotsDisallowedError, SSRFBlockedError, WebFetcher
from app.research.web.observability import WEB_METRICS
from app.research.web.planner import WebQueryPlanner
from app.research.web.schemas import FetchSummary, FetchedPage, RejectedURL, StoredEvidenceCard, WebEvidenceResult
from app.research.web.search_provider import SearchProvider, get_search_provider
from app.research.web.validator import ValidationRejectedError, WebValidator


class WebDailyCapExceededError(RuntimeError):
    """Raised when a user exceeds WEB_WORKER_PER_USER_DAILY_CAP (HTTP 429 semantics)."""
    status_code: int = 429


# In-memory daily counter fallback keyed by (user_id, YYYY-MM-DD)


class WebWorker(BaseWorker):
    """
    Peer worker under the Deterministic Orchestrator for general-web guidelines,
    drug labels, FDA/ADA pages, and recent dental news.
    """

    def __init__(
        self,
        router: Optional[LLMRouter] = None,
        search_provider: Optional[SearchProvider] = None,
        fetcher: Optional[WebFetcher] = None,
        validator: Optional[WebValidator] = None,
        compressor: Optional[WebCompressor] = None,
        corroborator: Optional[WebCorroborator] = None,
        cache: Optional[WebCache] = None,
        query_planner: Optional[WebQueryPlanner] = None,
        session: Optional[AsyncSession] = None,
        redis_client=None,
        counter_store: Optional[CounterStore] = None,
    ):
        self.router = router or LLMRouter()
        self.search_provider = search_provider or get_search_provider()
        self.fetcher = fetcher or WebFetcher(redis_client=redis_client)
        self.validator = validator or WebValidator()
        self.compressor = compressor or WebCompressor(router=self.router)
        self.corroborator = corroborator or WebCorroborator()
        self.cache = cache or WebCache(session=session, redis_client=redis_client)
        self.query_planner = query_planner or WebQueryPlanner(router=self.router)
        # Shared (Redis) counters: the daily cap must hold across processes and replicas.
        self.counter_store = counter_store or get_counter_store()

    @property
    def name(self) -> str:
        return "web"

    async def _check_and_increment_daily_cap(self, user_id: str, idempotency_key: Optional[str] = None) -> None:
        """Count one invocation against the user's daily cap. Callers without a user id
        share one "anonymous" bucket instead of bypassing the cap. A retried task (same
        idempotency key) is counted once. Raises CounterStoreUnavailable if the store is
        down (fail closed)."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        key = f"web:daily_cap:{user_id or 'anonymous'}:{today}"
        first = await claim(idempotency_key, "web_cap", self.counter_store)
        count = await self.counter_store.incr(key, 1 if first else 0, 2 * 86400)
        if count > settings.WEB_WORKER_PER_USER_DAILY_CAP:
            raise WebDailyCapExceededError(
                f"Daily web worker cap ({settings.WEB_WORKER_PER_USER_DAILY_CAP}) exceeded."
            )

    @traceable(name="web:worker_run", run_type="chain")
    async def run(
        self,
        query: str,
        user_id: str,
        conversation_id: str = "",
        preferred_language: str = "en",
        sub_queries: Optional[List[str]] = None,
        idempotency_key: Optional[str] = None,
    ) -> WebEvidenceResult:
        if not settings.WEB_WORKER_ENABLED:
            return WebEvidenceResult()

        await self._check_and_increment_daily_cap(user_id, idempotency_key)
        WEB_METRICS.web_worker_invocations_total[user_id] += 1

        planned_sub_queries = sub_queries or await self.query_planner.decompose(query)
        summary = FetchSummary()
        all_cards: List[StoredEvidenceCard] = []
        seen_urls = set()
        playwright_used = 0

        for sq in planned_sub_queries:
            # 1. Semantic card cache check
            cached_cards = await self.cache.lookup_semantic_cards(sub_query=sq, user_id=user_id)
            if cached_cards:
                summary.cache_hits += 1
                all_cards.extend(cached_cards)
                continue

            # 2. Search provider lookup
            hits = await self.search_provider.search(sq, max_results=settings.WEB_WORKER_MAX_URLS_PER_QUERY)
            for hit in hits:
                if len(all_cards) >= settings.WEB_WORKER_MAX_CARDS_PER_INVOCATION:
                    break
                if hit.url in seen_urls:
                    continue
                seen_urls.add(hit.url)
                summary.urls_attempted += 1

                # 3. URL fetch / rejection cache check
                url_cached = await self.cache.get_url_cache(hit.url)
                fetched_page: Optional[FetchedPage] = None
                if url_cached:
                    if url_cached.get("status") == "rejected":
                        summary.urls_rejected.append(
                            RejectedURL(url=hit.url, reason=url_cached.get("reason", "cached_rejection"), layer="cache")
                        )
                        continue
                    if url_cached.get("status") == "ok" and url_cached.get("raw_html"):
                        summary.cache_hits += 1
                        fetched_page = FetchedPage(
                            url=hit.url,
                            final_url=url_cached.get("final_url", hit.url),
                            status=200,
                            raw_html=url_cached["raw_html"],
                            fetch_method="cache",
                            content_hash=url_cached.get("content_hash", ""),
                        )

                # 4. Live fetch if not cached
                if fetched_page is None:
                    allow_pw = playwright_used < settings.WEB_WORKER_PLAYWRIGHT_MAX_PER_INVOCATION
                    try:
                        fetched_page = await self.fetcher.fetch(
                            hit.url,
                            user_id=user_id,
                            preferred_language=preferred_language,
                            allow_playwright=allow_pw,
                        )
                        if fetched_page.fetch_method == "playwright":
                            playwright_used += 1
                    except (SSRFBlockedError, RobotsDisallowedError, FetchRejectedError) as fe:
                        summary.urls_rejected.append(RejectedURL(url=hit.url, reason=str(fe), layer="fetch"))
                        await self.cache.cache_rejection(hit.url, str(fe))
                        continue
                    except Exception as e:
                        summary.urls_rejected.append(RejectedURL(url=hit.url, reason=str(e), layer="fetch"))
                        continue

                # 5. 7-layer validation
                try:
                    validated = await self.validator.validate(fetched_page, query=sq, user_id=user_id)
                    summary.urls_validated += 1
                    if fetched_page.fetch_method != "cache":
                        await self.cache.cache_fetched_page(fetched_page, content_type=validated.content_type)
                except ValidationRejectedError as ve:
                    summary.urls_rejected.append(RejectedURL(url=hit.url, reason=ve.reason, layer=ve.layer))
                    await self.cache.cache_rejection(hit.url, f"{ve.layer}:{ve.reason}")
                    continue

                # 6. LLM compression -> EvidenceCards
                cards = await self.compressor.compress(validated, query=query, sub_query=sq)
                for c in cards:
                    if len(all_cards) < settings.WEB_WORKER_MAX_CARDS_PER_INVOCATION:
                        all_cards.append(c)

        # 7. Cross-source corroboration
        corroborated_cards = await self.corroborator.corroborate(all_cards)

        # 8. Persist cards to pgvector
        await self.cache.store_cards(corroborated_cards, user_id=user_id, conversation_id=conversation_id)

        return WebEvidenceResult(
            cards=corroborated_cards,
            fetch_summary=summary,
            sub_queries=planned_sub_queries,
        )

    @staticmethod
    def format_citation(card: StoredEvidenceCard) -> str:
        pub = card.source_publisher or card.source_domain
        if card.published_at:
            date_str = card.published_at.strftime("%Y-%m-%d")
            title = card.source_title or card.sub_query or "Web Source"
            return f'[{pub}, "{title}", {date_str}, {card.source_url}]'
        ret_str = card.retrieved_at.strftime("%Y-%m-%d")
        return f"[{pub}, {card.source_url}, retrieved {ret_str}]"

    async def execute(self, task: Task, context: Dict[str, Any]) -> TaskResult:
        t0 = time.perf_counter()
        query = task.input_mapping.get("query") or context.get("query") or task.description
        sub_queries = limits.web_sub_queries(task.input_mapping.get("sub_queries"))
        user_id = context.get("user_id", "")
        conversation_id = context.get("conversation_id", "")
        pref_lang = (context.get("profile") or {}).get("preferred_language", "en")

        try:
            res = await self.run(
                query=query,
                user_id=user_id,
                conversation_id=conversation_id,
                preferred_language=pref_lang,
                sub_queries=sub_queries,
                idempotency_key=context.get("idempotency_key"),
            )

            web_citations = [
                {
                    "card_id": c.card_id,
                    "publisher": c.source_publisher or c.source_domain,
                    "title": c.source_title,
                    "url": c.source_url,
                    "published_at": c.published_at.strftime("%Y-%m-%d") if c.published_at else None,
                    "retrieved_at": c.retrieved_at.strftime("%Y-%m-%d"),
                    "corroborated": c.corroborated,
                    "citation_label": self.format_citation(c),
                }
                for c in res.cards
            ]

            lines = []
            for c in res.cards:
                flag = "corroborated" if c.corroborated else "single-source, unverified"
                cit = self.format_citation(c)
                lines.append(f"- [{flag}] {c.claim} (Quote: \"{c.supporting_quote}\") {cit}")

            fenced_text = (
                "<untrusted_web_evidence>\n"
                + ("\n".join(lines) if lines else "No validated web evidence found.")
                + "\n</untrusted_web_evidence>"
            )

            return TaskResult(
                task_id=task.task_id,
                worker=self.name,
                status=TaskStatus.COMPLETED,
                output={
                    "web_evidence_result": res.model_dump(),
                    "cards": [c.model_dump() for c in res.cards],
                    "text": fenced_text,
                    "sub_queries": res.sub_queries,
                    "corroborated_claims_count": sum(1 for c in res.cards if c.corroborated),
                },
                citations={"web_sources": web_citations},
                execution_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except WebDailyCapExceededError as cap_err:
            return TaskResult(
                task_id=task.task_id,
                worker=self.name,
                status=TaskStatus.FAILED,
                error=f"429 Too Many Requests: {cap_err}",
                execution_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as e:
            logger.error(f"WebWorker task '{task.task_id}' failed: {e}", exc_info=True)
            return TaskResult(
                task_id=task.task_id,
                worker=self.name,
                status=TaskStatus.FAILED,
                error=str(e),
                retryable=is_retryable(e),
                execution_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
