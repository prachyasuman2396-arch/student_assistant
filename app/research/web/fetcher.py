import asyncio
import hashlib
import time
import urllib.robotparser
from typing import Dict, Optional
from urllib.parse import urlsplit

import httpx

from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.core.safe_http import (
    CrossHostRedirect,
    FetchRejectedError,
    SafeHttpClient,
    SSRFBlockedError,
    check_url,
    is_ip_disallowed,
    resolve_validated,
    system_resolver,
)
from app.research.web.observability import WEB_METRICS, log_security_event
from app.research.web.schemas import FetchedPage

# Re-exported: callers import these from the fetcher module.
__all__ = [
    "FetchRejectedError",
    "RobotsDisallowedError",
    "SSRFBlockedError",
    "WebFetcher",
    "is_ip_disallowed",
    "resolve_and_validate_url",
]


MAX_CROSS_HOST_REDIRECTS = 3


class RobotsDisallowedError(PermissionError):
    """Raised when robots.txt disallows crawling the target path."""


async def resolve_and_validate_url(url: str, user_id: str = "") -> tuple[str, str, str]:
    """Validate ``url`` and resolve it once. Returns (url, hostname, pinned_ip)."""
    try:
        target = check_url(url)
        ips = await resolve_validated(target, system_resolver)
    except SSRFBlockedError as exc:
        log_security_event("ssrf_blocked", url, user_id, str(exc))
        raise
    return target.url, target.host, ips[0]


class _RobotsCacheEntry:
    def __init__(self, rules_text: str, expires_at: float):
        self.rules_text = rules_text
        self.expires_at = expires_at


class WebFetcher:
    """
    Web fetcher for the research worker. Every request (robots.txt, the page and
    each redirect hop) goes through app.core.safe_http.SafeHttpClient: HTTPS only,
    one validated DNS resolution per host, connections pinned to that IP, manual
    redirect re-validation, a byte cap and a content-type allowlist.

    Playwright is off by default. When enabled, every browser request (document,
    subresource, XHR) is validated first and private targets are aborted. Browsers
    resolve DNS themselves, so pinning is not possible there; keep it disabled on
    hosts that can reach internal services.
    """

    def __init__(
        self,
        redis_client=None,
        safe_http: Optional[SafeHttpClient] = None,
        playwright_fetcher=None,
    ):
        self.redis = redis_client
        self.user_agent = f"StudentAssistantBot/1.0 (+contact:{settings.SUPPORT_EMAIL})"
        self.http = safe_http or SafeHttpClient(
            timeout=settings.WEB_WORKER_FETCH_TIMEOUT_S,
            max_bytes=settings.WEB_WORKER_MAX_FETCH_MB * 1024 * 1024,
            user_agent=self.user_agent,
        )
        self._playwright_fetcher = playwright_fetcher
        # Strong references: with a WeakValueDictionary an idle domain's semaphore could be
        # collected and recreated, so the per-domain limit was not reliable.
        self._domain_semaphores: Dict[str, asyncio.Semaphore] = {}
        # One page fetch per domain at a time (politeness), and a global cap per process.
        self._global_semaphore = asyncio.Semaphore(settings.WEB_WORKER_MAX_CONCURRENT_FETCHES)
        self._local_robots_cache: Dict[str, _RobotsCacheEntry] = {}

    def _get_domain_semaphore(self, domain: str) -> asyncio.Semaphore:
        sem = self._domain_semaphores.get(domain)
        if sem is None:
            sem = asyncio.Semaphore(1)
            self._domain_semaphores[domain] = sem
        return sem

    def _is_allowed_by_robots_text(self, robots_txt: str, path: str) -> bool:
        try:
            import protego
            rp = protego.Protego.parse(robots_txt)
            return rp.can_fetch(path, self.user_agent)
        except ImportError:
            parser = urllib.robotparser.RobotFileParser()
            parser.parse(robots_txt.splitlines())
            return parser.can_fetch(self.user_agent, path)

    async def check_robots(
        self, domain: str, path: str, user_id: str = "", pinned_ip: Optional[str] = None
    ) -> bool:
        cache_key = f"web:robots:{domain}"
        robots_txt: Optional[str] = None

        if self.redis is not None:
            try:
                cached = await self.redis.get(cache_key)
                if cached is not None:
                    robots_txt = cached.decode("utf-8") if isinstance(cached, bytes) else str(cached)
            except Exception as e:
                logger.warning(f"Redis robots cache read failed for {domain}: {e}")

        if robots_txt is None:
            local = self._local_robots_cache.get(domain)
            if local and local.expires_at > time.time():
                robots_txt = local.rules_text

        if robots_txt is None:
            try:
                resp = await self.http.get(
                    f"https://{domain}/robots.txt",
                    headers={"User-Agent": self.user_agent},
                    allowed_content_types={"text/plain", "text/html"},
                    max_bytes=512 * 1024,
                    pin=(domain, pinned_ip) if pinned_ip else None,
                )
                robots_txt = resp.text
            except SSRFBlockedError as exc:
                log_security_event("ssrf_blocked", f"https://{domain}/robots.txt", user_id, str(exc))
                raise
            except (FetchRejectedError, httpx.HTTPError) as exc:  # missing/unreachable robots.txt means allow
                logger.info(f"No usable robots.txt for {domain}: {exc}")
                robots_txt = ""

            self._local_robots_cache[domain] = _RobotsCacheEntry(robots_txt, time.time() + 86400)
            if self.redis is not None:
                try:
                    await self.redis.set(cache_key, robots_txt, ex=86400)
                except Exception as e:
                    logger.warning(f"Redis robots cache write failed for {domain}: {e}")

        return self._is_allowed_by_robots_text(robots_txt, path or "/")

    async def _guard_browser_request(self, route) -> None:
        """Playwright route handler: abort any request that fails the SSRF policy."""
        url = route.request.url
        if url.startswith(("data:", "blob:")):
            await route.continue_()
            return
        try:
            await self.http.validate(url)
        except SSRFBlockedError as exc:
            log_security_event("ssrf_blocked", url, "", f"playwright: {exc}")
            await route.abort("blockedbyclient")
            return
        await route.continue_()

    async def _playwright_fetch(self, url: str, preferred_language: str) -> str:
        if self._playwright_fetcher is not None:
            return await self._playwright_fetcher(url)
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                context = await browser.new_context(
                    user_agent=self.user_agent,
                    locale=preferred_language,
                    service_workers="block",
                )
                await context.route("**/*", self._guard_browser_request)
                page = await context.new_page()
                await page.goto(url, wait_until="networkidle", timeout=20000)
                return await page.content()
            finally:
                await browser.close()

    @traceable(name="web:fetch", run_type="tool")
    async def fetch(
        self,
        url: str,
        user_id: str,
        preferred_language: str = "en",
        allow_playwright: bool = True,
    ) -> FetchedPage:
        t0 = time.perf_counter()
        current = url
        # Same-host redirects are followed by the HTTP client. A redirect to another host
        # comes back here, so that host gets its own SSRF validation, robots.txt check and
        # domain limit (holding two domain semaphores at once could deadlock).
        for _hop in range(MAX_CROSS_HOST_REDIRECTS + 1):
            # One validated resolution per host, reused for robots.txt and the page.
            current_url, host, pinned_ip = await resolve_and_validate_url(current, user_id=user_id)
            path = urlsplit(current_url).path or "/"

            if not await self.check_robots(host, path, user_id=user_id, pinned_ip=pinned_ip):
                WEB_METRICS.web_fetch_rejections_total["robots_disallowed"] += 1
                raise RobotsDisallowedError(f"robots.txt disallows fetching {current_url}")

            headers = {
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": preferred_language,
            }
            async with self._get_domain_semaphore(host), self._global_semaphore:
                try:
                    resp = await self.http.get(
                        current_url,
                        headers=headers,
                        allowed_content_types={"text/html", "application/xhtml+xml"},
                        pin=(host, pinned_ip),
                        follow_cross_host=False,
                    )
                    break
                except CrossHostRedirect as redirect:
                    current = redirect.url
                    continue
                except SSRFBlockedError as exc:
                    log_security_event("ssrf_blocked", url, user_id, str(exc))
                    raise
                except FetchRejectedError as exc:
                    reason = "size_exceeded" if "exceeds" in str(exc) else "rejected"
                    WEB_METRICS.web_fetch_rejections_total[reason] += 1
                    raise
        else:
            WEB_METRICS.web_fetch_rejections_total["rejected"] += 1
            raise FetchRejectedError(f"More than {MAX_CROSS_HOST_REDIRECTS} cross-host redirects.")

        raw_html = resp.text
        final_url = resp.final_url
        fetch_method = "httpx"
        # JS-rendered SPA fallback (disabled unless WEB_WORKER_PLAYWRIGHT_ENABLED)
        if (
            allow_playwright
            and settings.WEB_WORKER_PLAYWRIGHT_ENABLED
            and len(resp.body) < 5120
            and "<main" not in raw_html.lower()
            and "<article" not in raw_html.lower()
        ):
            try:
                raw_html = await self._playwright_fetch(final_url, preferred_language)
                fetch_method = "playwright"
            except Exception as pw_err:
                logger.warning(f"Playwright fallback failed for {final_url}: {pw_err}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        WEB_METRICS.web_fetch_duration_seconds[resp.host].append(round(latency_ms / 1000.0, 4))
        chash = hashlib.sha256(raw_html.encode("utf-8")).hexdigest()

        return FetchedPage(
            url=url,
            final_url=final_url,
            status=resp.status,
            content_type=resp.content_type,
            raw_html=raw_html,
            fetch_method=fetch_method,
            fetch_latency_ms=round(latency_ms, 2),
            content_hash=chash,
        )
