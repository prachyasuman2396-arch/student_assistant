"""Phase 4.3 / 4.4: bounded concurrent fetching, a time budget, and redirect re-checks."""
import asyncio
import gc
import socket
import time
from collections import defaultdict
from typing import List
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.core.config import settings
from app.core.safe_http import SafeHttpClient
from app.research.web.fetcher import RobotsDisallowedError, WebFetcher
from app.research.web.schemas import FetchedPage, StoredEvidenceCard, ValidatedPage, WebSearchHit
from app.research.web.worker import WebWorker

PAGE = "<html><body><main><article>" + ("Guideline paragraph. " * 100) + "</article></main></body></html>"


def _public_dns(host, port, *args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


class Network:
    """Async fake transport: per-host latency, in-flight tracking, scripted responses."""

    def __init__(self, delay=0.05, routes=None):
        self.delay = delay
        self.routes = routes or {}
        self.in_flight = defaultdict(int)
        self.peak = defaultdict(int)
        self.total_in_flight = 0
        self.total_peak = 0
        self.requests: List[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.headers["host"]
        path = request.url.path
        self.requests.append(f"{host}{path}")
        if path == "/robots.txt":
            return httpx.Response(200, text=self.routes.get(f"{host}/robots.txt", "User-agent: *\nAllow: /"))
        self.in_flight[host] += 1
        self.total_in_flight += 1
        self.peak[host] = max(self.peak[host], self.in_flight[host])
        self.total_peak = max(self.total_peak, self.total_in_flight)
        try:
            await asyncio.sleep(self.delay)
            route = self.routes.get(f"{host}{path}")
            if isinstance(route, tuple):  # (status, location)
                return httpx.Response(route[0], headers={"location": route[1]})
            return httpx.Response(200, text=PAGE, headers={"content-type": "text/html"})
        finally:
            self.in_flight[host] -= 1
            self.total_in_flight -= 1


def _fetcher(net: Network) -> WebFetcher:
    return WebFetcher(safe_http=SafeHttpClient(transport=httpx.MockTransport(net)))


# ---------------------------------------------------------------- fetcher ----
async def test_same_domain_fetches_never_overlap_but_other_domains_do():
    net = Network()
    f = _fetcher(net)
    urls = [f"https://www.ada.org/p{i}" for i in range(3)] + [f"https://medlineplus.gov/p{i}" for i in range(3)]
    with patch("socket.getaddrinfo", side_effect=_public_dns):
        await asyncio.gather(*(f.fetch(u, user_id="u1") for u in urls))
    assert net.peak["www.ada.org"] == 1 and net.peak["medlineplus.gov"] == 1
    assert net.total_peak == 2


def test_domain_limiter_survives_garbage_collection():
    f = WebFetcher(safe_http=MagicMock())
    first = id(f._get_domain_semaphore("www.ada.org"))
    gc.collect()
    assert id(f._get_domain_semaphore("www.ada.org")) == first


async def test_global_limit_caps_concurrent_fetches(monkeypatch):
    monkeypatch.setattr(settings, "WEB_WORKER_MAX_CONCURRENT_FETCHES", 2)
    net = Network()
    f = _fetcher(net)
    urls = [f"https://host{i}.nih.gov/p" for i in range(6)]
    with patch("socket.getaddrinfo", side_effect=_public_dns):
        await asyncio.gather(*(f.fetch(u, user_id="u1") for u in urls))
    assert net.total_peak == 2


async def test_cross_host_redirect_rechecks_robots_for_the_new_host():
    net = Network(routes={
        "www.ada.org/guide": (301, "https://evil-mirror.example.com/copied"),
        "evil-mirror.example.com/robots.txt": "User-agent: *\nDisallow: /copied",
    })
    with patch("socket.getaddrinfo", side_effect=_public_dns):
        with pytest.raises(RobotsDisallowedError):
            await _fetcher(net).fetch("https://www.ada.org/guide", user_id="u1")
    assert "evil-mirror.example.com/robots.txt" in net.requests
    assert "evil-mirror.example.com/copied" not in net.requests  # never fetched


async def test_cross_host_redirect_is_followed_when_allowed():
    net = Network(routes={"www.ada.org/old": (302, "https://medlineplus.gov/new")})
    with patch("socket.getaddrinfo", side_effect=_public_dns):
        page = await _fetcher(net).fetch("https://www.ada.org/old", user_id="u1")
    assert page.final_url == "https://medlineplus.gov/new" and page.url == "https://www.ada.org/old"
    assert "medlineplus.gov/robots.txt" in net.requests


async def test_same_host_redirect_is_followed():
    net = Network(routes={"www.ada.org/a": (301, "/b")})
    with patch("socket.getaddrinfo", side_effect=_public_dns):
        page = await _fetcher(net).fetch("https://www.ada.org/a", user_id="u1")
    assert page.final_url == "https://www.ada.org/b"


# ----------------------------------------------------------------- worker ----
def _card(url, claim="Fluoride varnish reduces caries."):
    return StoredEvidenceCard(card_id=url, claim=claim, supporting_quote=claim, source_url=url,
                              source_domain=url.split("/")[2], source_publisher="P", sub_query="q")


def _worker(fetch, hits_per_query=3, search=None, store=None):
    search_provider = MagicMock()
    search_provider.search = search or AsyncMock(side_effect=lambda sq, max_results=5: [
        WebSearchHit(url=f"https://site{i}-{abs(hash(sq)) % 1000}.nih.gov/{i}", title="t", snippet="s")
        for i in range(hits_per_query)])
    fetcher = MagicMock()
    fetcher.fetch = AsyncMock(side_effect=fetch)
    validator = MagicMock()

    async def validate(page, query, user_id):
        return ValidatedPage(url=page.url, final_url=page.final_url, domain=page.final_url.split("/")[2],
                             publisher="P", title="T", main_content="x" * 2000, content_type="article",
                             source_credibility=8.0, relevance_score=0.9)

    validator.validate = AsyncMock(side_effect=validate)
    compressor = MagicMock()
    compressor.compress = AsyncMock(side_effect=lambda v, query, sub_query: [_card(v.final_url)])
    corroborator = MagicMock()
    corroborator.corroborate = AsyncMock(side_effect=lambda cards: cards)
    cache = MagicMock()
    cache.lookup_semantic_cards = AsyncMock(return_value=[])
    cache.get_url_cache = AsyncMock(return_value=None)
    cache.cache_fetched_page = AsyncMock()
    cache.cache_rejection = AsyncMock()
    cache.store_cards = AsyncMock()
    from tests.fakes import InMemoryCounterStore

    return WebWorker(router=MagicMock(), search_provider=search_provider, fetcher=fetcher, validator=validator,
                     compressor=compressor, corroborator=corroborator, cache=cache,
                     query_planner=MagicMock(), counter_store=store or InMemoryCounterStore())


async def _slow_fetch(url, **kw):
    await asyncio.sleep(0.2)
    return FetchedPage(url=url, final_url=url, status=200, raw_html=PAGE)


async def test_sub_queries_and_urls_are_fetched_concurrently():
    worker = _worker(_slow_fetch)
    start = time.perf_counter()
    res = await worker.run(query="q", user_id="u1", sub_queries=["a", "b"])
    elapsed = time.perf_counter() - start
    assert len(res.cards) == 6
    assert elapsed < 0.2 * 6 / 2  # sequential would take 1.2 s


async def test_time_budget_returns_partial_results(monkeypatch):
    monkeypatch.setattr(settings, "WEB_WORKER_TIME_BUDGET_S", 0.5)

    async def fetch(url, **kw):
        if url.endswith("/2"):
            await asyncio.sleep(30)  # a hung site
        return FetchedPage(url=url, final_url=url, status=200, raw_html=PAGE)

    start = time.perf_counter()
    res = await _worker(fetch).run(query="q", user_id="u1", sub_queries=["a"])
    assert time.perf_counter() - start < 1.5
    assert len(res.cards) == 2
    assert res.fetch_summary.timed_out is True


async def test_one_failing_search_does_not_sink_the_others():
    async def search(sq, max_results=5):
        if sq == "bad":
            raise RuntimeError("search provider 500")
        return [WebSearchHit(url="https://medlineplus.gov/good", title="t", snippet="s")]

    res = await _worker(_slow_fetch, search=AsyncMock(side_effect=search)).run(
        query="q", user_id="u1", sub_queries=["bad", "good"])
    assert [c.source_url for c in res.cards] == ["https://medlineplus.gov/good"]
    assert any(r.layer == "search" for r in res.fetch_summary.urls_rejected)


async def test_card_order_is_deterministic_and_capped(monkeypatch):
    monkeypatch.setattr(settings, "WEB_WORKER_MAX_CARDS_PER_INVOCATION", 4)

    async def jittery(url, **kw):
        await asyncio.sleep(0.01 * (hash(url) % 5))
        return FetchedPage(url=url, final_url=url, status=200, raw_html=PAGE)

    worker = _worker(jittery)
    first = [c.source_url for c in (await worker.run(query="q", user_id="u1", sub_queries=["a", "b"])).cards]
    second = [c.source_url for c in (await worker.run(query="q", user_id="u2", sub_queries=["a", "b"])).cards]
    assert first == second and len(first) == 4
