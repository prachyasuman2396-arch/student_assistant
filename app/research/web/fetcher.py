import asyncio
import hashlib
import ipaddress
import socket
import time
import urllib.robotparser
import weakref
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse, urljoin

import httpx

from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.research.web.observability import WEB_METRICS, log_security_event
from app.research.web.schemas import FetchedPage


class SSRFBlockedError(ValueError):
    """Raised when a URL or redirect resolves to a disallowed IP or scheme."""


class RobotsDisallowedError(PermissionError):
    """Raised when robots.txt disallows crawling the target path."""


class FetchRejectedError(ValueError):
    """Raised when HTTP fetch violates size, status, or content rules."""


def is_ip_disallowed(ip_str: str) -> bool:
    """
    Returns True if IP is private (RFC1918), loopback, link-local (169.254/16),
    unique-local (fc00::/7), multicast, reserved, or unspecified.
    """
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


async def resolve_and_validate_url(url: str, user_id: str = "") -> Tuple[str, str, str]:
    """
    1. Enforce HTTPS only, reject userinfo, encoded payload fragments, and URLs > 2KB.
    2. Resolve DNS via asyncio + socket.getaddrinfo and reject ANY disallowed IP.
    Returns (normalized_url, hostname, pinned_ip).
    """
    if not url or len(url.encode("utf-8")) > 2048:
        raise SSRFBlockedError("URL is empty or exceeds 2KB limit.")

    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        log_security_event("ssrf_blocked", url, user_id, f"Disallowed scheme: {parsed.scheme}")
        raise SSRFBlockedError(f"HTTPS only: scheme '{parsed.scheme}' rejected.")

    if parsed.username or parsed.password:
        log_security_event("ssrf_blocked", url, user_id, "Userinfo in URL rejected")
        raise SSRFBlockedError("URL userinfo is not allowed.")

    if parsed.fragment and ("%" in parsed.fragment or "javascript:" in parsed.fragment.lower()):
        log_security_event("ssrf_blocked", url, user_id, "Suspicious encoded fragment")
        raise SSRFBlockedError("Encoded payload in URL fragment rejected.")

    host = parsed.hostname
    if not host:
        raise SSRFBlockedError("Missing hostname.")

    port = parsed.port or 443
    loop = asyncio.get_running_loop()
    try:
        addr_info = await loop.run_in_executor(
            None, socket.getaddrinfo, host, port, socket.AF_UNSPEC, socket.SOCK_STREAM
        )
    except socket.gaierror as e:
        raise SSRFBlockedError(f"DNS resolution failed for {host}: {e}")

    if not addr_info:
        raise SSRFBlockedError(f"No DNS records returned for {host}.")

    pinned_ip = ""
    for family, _type, _proto, _canonname, sockaddr in addr_info:
        ip_str = sockaddr[0]
        if is_ip_disallowed(ip_str):
            log_security_event("ssrf_blocked", url, user_id, f"Resolved to disallowed IP {ip_str}")
            raise SSRFBlockedError(f"SSRF blocked: {host} resolved to disallowed IP {ip_str}.")
        if not pinned_ip:
            pinned_ip = ip_str

    return url, host, pinned_ip


class _RobotsCacheEntry:
    def __init__(self, rules_text: str, expires_at: float):
        self.rules_text = rules_text
        self.expires_at = expires_at


class WebFetcher:
    """
    Async web fetcher with mandatory SSRF guard, IP pinning, manual redirect checks,
    robots.txt respect (24h cached), per-domain concurrency cap (Semaphore(1)),
    10MB streaming abort cap, and bounded Playwright JS fallback.
    """

    def __init__(
        self,
        redis_client=None,
        http_client_factory=None,
        playwright_fetcher=None,
    ):
        self.redis = redis_client
        self._http_client_factory = http_client_factory
        self._playwright_fetcher = playwright_fetcher
        self._domain_semaphores: weakref.WeakValueDictionary[str, asyncio.Semaphore] = weakref.WeakValueDictionary()
        self._local_robots_cache: Dict[str, _RobotsCacheEntry] = {}
        self.user_agent = f"StudentAssistantBot/1.0 (+contact:{settings.SUPPORT_EMAIL})"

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

    async def check_robots(self, domain: str, path: str, user_id: str = "") -> bool:
        cache_key = f"web:robots:{domain}"
        robots_txt: Optional[str] = None

        if self.redis is not None:
            try:
                cached = await self.redis.get(cache_key)
                if cached is not None:
                    robots_txt = cached.decode("utf-8") if isinstance(cached, bytes) else str(cached)
            except Exception as e:
                logger.debug(f"Redis robots cache read error: {e}")

        if robots_txt is None:
            local = self._local_robots_cache.get(domain)
            if local and local.expires_at > time.time():
                robots_txt = local.rules_text

        if robots_txt is None:
            robots_url = f"https://{domain}/robots.txt"
            try:
                _, _, pinned_ip = await resolve_and_validate_url(robots_url, user_id=user_id)
                client = self._build_client(pinned_ip=pinned_ip, hostname=domain, timeout=10.0)
                async with client:
                    resp = await client.get(robots_url, headers={"User-Agent": self.user_agent})
                    robots_txt = resp.text if resp.status_code == 200 else ""
            except SSRFBlockedError:
                raise
            except Exception:
                robots_txt = ""

            self._local_robots_cache[domain] = _RobotsCacheEntry(robots_txt, time.time() + 86400)
            if self.redis is not None:
                try:
                    await self.redis.set(cache_key, robots_txt, ex=86400)
                except Exception:
                    pass

        return self._is_allowed_by_robots_text(robots_txt, path or "/")

    def _build_client(self, pinned_ip: str, hostname: str, timeout: float) -> httpx.AsyncClient:
        if self._http_client_factory is not None:
            return self._http_client_factory(pinned_ip=pinned_ip, hostname=hostname, timeout=timeout)
        return httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
        )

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
                )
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
        current_url, host, pinned_ip = await resolve_and_validate_url(url, user_id=user_id)
        parsed = urlparse(current_url)

        allowed = await self.check_robots(host, parsed.path or "/", user_id=user_id)
        if not allowed:
            WEB_METRICS.web_fetch_rejections_total["robots_disallowed"] += 1
            raise RobotsDisallowedError(f"robots.txt disallows fetching {current_url}")

        max_bytes = settings.WEB_WORKER_MAX_FETCH_MB * 1024 * 1024
        sem = self._get_domain_semaphore(host)
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": preferred_language,
        }

        async with sem:
            redirects_followed = 0
            final_url = current_url
            status_code = 200
            content_type = "text/html"
            raw_html = ""

            while True:
                client = self._build_client(
                    pinned_ip=pinned_ip,
                    hostname=host,
                    timeout=settings.WEB_WORKER_FETCH_TIMEOUT_S,
                )
                async with client:
                    req_headers = {**headers, "Host": host}
                    async with client.stream(
                        "GET",
                        final_url,
                        headers=req_headers,
                        extensions={"sni_hostname": host},
                    ) as resp:
                        status_code = resp.status_code
                        content_type = resp.headers.get("content-type", "text/html")

                        if status_code in (301, 302, 303, 307, 308):
                            if redirects_followed >= 3:
                                raise FetchRejectedError("Exceeded max redirects (3).")
                            loc = resp.headers.get("location")
                            if not loc:
                                raise FetchRejectedError("Redirect without Location header.")
                            next_url = urljoin(final_url, loc)
                            # Re-run mandatory SSRF validation on every redirect target
                            final_url, host, pinned_ip = await resolve_and_validate_url(
                                next_url, user_id=user_id
                            )
                            redirects_followed += 1
                            continue

                        cl_header = resp.headers.get("content-length")
                        if cl_header and int(cl_header) > max_bytes:
                            WEB_METRICS.web_fetch_rejections_total["size_exceeded"] += 1
                            raise FetchRejectedError(f"Content-Length {cl_header} exceeds 10MB limit.")

                        chunks: List[bytes] = []
                        total_bytes = 0
                        async for chunk in resp.aiter_bytes(chunk_size=65536):
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                WEB_METRICS.web_fetch_rejections_total["size_exceeded"] += 1
                                raise FetchRejectedError("Streamed response exceeded 10MB limit.")
                            chunks.append(chunk)

                        raw_bytes = b"".join(chunks)
                        raw_html = raw_bytes.decode("utf-8", errors="replace")
                        break

        fetch_method = "httpx"
        # JS-rendered SPA fallback
        if (
            allow_playwright
            and settings.WEB_WORKER_PLAYWRIGHT_ENABLED
            and status_code == 200
            and len(raw_html.encode("utf-8")) < 5120
            and "<main" not in raw_html.lower()
            and "<article" not in raw_html.lower()
        ):
            try:
                raw_html = await self._playwright_fetch(final_url, preferred_language)
                fetch_method = "playwright"
            except Exception as pw_err:
                logger.warning(f"Playwright fallback failed for {final_url}: {pw_err}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        WEB_METRICS.web_fetch_duration_seconds[host].append(round(latency_ms / 1000.0, 4))
        chash = hashlib.sha256(raw_html.encode("utf-8")).hexdigest()

        return FetchedPage(
            url=url,
            final_url=final_url,
            status=status_code,
            content_type=content_type,
            raw_html=raw_html,
            fetch_method=fetch_method,
            fetch_latency_ms=round(latency_ms, 2),
            content_hash=chash,
        )
