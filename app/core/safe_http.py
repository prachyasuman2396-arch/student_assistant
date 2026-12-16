"""The single hardened path for every outbound fetch of a user- or LLM-chosen URL.

Guarantees, per hop (the first request and every redirect):

* HTTPS on port 443 only; no userinfo; URL at most 2 KB.
* Hostnames that are non-canonical IP literals (decimal, hex, octal, short forms)
  are rejected outright.
* DNS is resolved exactly once. Every returned address must be a public unicast
  address: private, loopback, link-local, CGNAT, multicast, reserved, unspecified
  and IPv4-in-IPv6 (mapped, 6to4, Teredo, NAT64) forms that embed one are refused.
* The connection goes only to those validated, pinned IPs (the next is tried if one
  is unreachable). TLS still uses the real
  hostname for SNI and certificate verification, and the Host header is preserved,
  so a DNS answer that changes between check and connect (rebinding) cannot
  redirect the connection.
* Redirects are followed manually (at most ``max_redirects``) and each target is
  validated and pinned again.
* The body is streamed and aborted past ``max_bytes``; only allowlisted content
  types are returned.
"""
from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Iterable, List, Mapping, Optional, Sequence
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

Resolver = Callable[[str, int], Awaitable[List[str]]]

DEFAULT_CONTENT_TYPES = frozenset({"text/html", "application/xhtml+xml", "text/plain"})
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
MAX_URL_BYTES = 2048
# Hop-by-hop or credential headers never forwarded across a redirect.
_STRIP_ON_REDIRECT = frozenset({"authorization", "cookie", "proxy-authorization", "host"})

_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_NUMERIC_HOST = re.compile(r"^(0x[0-9a-f]+|[0-9]+)(\.(0x[0-9a-f]+|[0-9]+))*\.?$", re.IGNORECASE)


class SSRFBlockedError(ValueError):
    """The URL, or a redirect target, is not an allowed public HTTPS destination."""


class FetchRejectedError(ValueError):
    """The response violated a size, status, redirect or content-type rule."""


def _embedded_ipv4(ip: ipaddress.IPv6Address) -> Optional[ipaddress.IPv4Address]:
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip.sixtofour is not None:
        return ip.sixtofour
    if ip.teredo is not None:
        return ip.teredo[1]
    if ip in _NAT64:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def is_ip_disallowed(ip_str: str) -> bool:
    """True unless ``ip_str`` is a public, unicast address (fails closed)."""
    try:
        ip = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = _embedded_ipv4(ip)
        if embedded is not None and is_ip_disallowed(str(embedded)):
            return True
    # is_global is False for RFC1918, loopback, link-local, CGNAT (100.64/10),
    # unique-local, documentation, benchmarking, reserved and unspecified ranges.
    return (not ip.is_global) or ip.is_multicast


@dataclass(frozen=True)
class Target:
    url: str
    host: str
    port: int


def check_url(url: str) -> Target:
    """Syntactic checks that need no DNS. Raises SSRFBlockedError."""
    if not url or len(url.encode("utf-8")) > MAX_URL_BYTES:
        raise SSRFBlockedError("SSRF policy: URL is empty or longer than 2 KB.")
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError as exc:
        raise SSRFBlockedError(f"SSRF policy: malformed URL ({exc}).") from exc
    if parts.scheme.lower() != "https":
        raise SSRFBlockedError(f"SSRF policy: only https is allowed, got '{parts.scheme}'.")
    if parts.username is not None or parts.password is not None:
        raise SSRFBlockedError("SSRF policy: credentials in URL are not allowed.")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise SSRFBlockedError("SSRF policy: URL has no host.")
    if port not in (None, 443):
        raise SSRFBlockedError(f"SSRF policy: only port 443 is allowed, got {port}.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
        if _NUMERIC_HOST.match(host):
            raise SSRFBlockedError(f"SSRF policy: non-canonical IP literal '{host}' is not allowed.")
    if literal is not None and is_ip_disallowed(str(literal)):
        raise SSRFBlockedError(f"SSRF policy: {host} is a disallowed IP.")
    return Target(url=urlunsplit(parts._replace(fragment="")), host=host, port=443)


async def system_resolver(host: str, port: int) -> List[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.run_in_executor(
        None, socket.getaddrinfo, host, port, socket.AF_UNSPEC, socket.SOCK_STREAM
    )
    return [str(info[4][0]) for info in infos]


async def resolve_validated(target: Target, resolver: Resolver) -> List[str]:
    """Resolve once; every address must be allowed. Returns the IPs to connect to, in order."""
    try:
        literal = ipaddress.ip_address(target.host)
    except ValueError:
        literal = None
    if literal is not None:
        return [str(literal)]
    try:
        ips = await resolver(target.host, target.port)
    except (OSError, socket.gaierror) as exc:
        raise SSRFBlockedError(f"SSRF policy: DNS resolution failed for {target.host}.") from exc
    if not ips:
        raise SSRFBlockedError(f"SSRF policy: no DNS records for {target.host}.")
    for ip in ips:
        if is_ip_disallowed(ip):
            raise SSRFBlockedError(f"SSRF policy: {target.host} resolved to disallowed IP {ip}.")
    return list(dict.fromkeys(ips))


def pinned_url(target: Target, ip: str) -> str:
    """The request URL with the host replaced by the pinned IP."""
    parts = urlsplit(target.url)
    netloc = f"[{ip}]" if ":" in ip else ip
    return urlunsplit(parts._replace(netloc=netloc))


class CrossHostRedirect(Exception):
    """Raised instead of following a redirect to another host when the caller asked to
    handle those itself (``follow_cross_host=False``), e.g. to re-check robots.txt."""

    def __init__(self, url: str, from_host: str):
        self.url = url
        self.from_host = from_host
        super().__init__(f"Redirect from {from_host} to {url}")


@dataclass
class SafeResponse:
    url: str
    final_url: str
    host: str
    pinned_ip: str
    status: int
    content_type: str
    headers: Mapping[str, str]
    body: bytes
    redirects: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


class SafeHttpClient:
    """Fetches public HTTPS URLs under the guarantees in the module docstring.

    ``transport`` and ``resolver`` are injected so tests run without sockets or DNS.
    """

    def __init__(
        self,
        *,
        resolver: Resolver = system_resolver,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout: float = 15.0,
        max_bytes: int = 2 * 1024 * 1024,
        max_redirects: int = 3,
        allowed_content_types: Iterable[str] = DEFAULT_CONTENT_TYPES,
        user_agent: str = "StudentAssistantBot/1.0",
    ) -> None:
        self._resolver = resolver
        self._transport = transport
        self._timeout = timeout
        self._max_bytes = max_bytes
        self._max_redirects = max_redirects
        self._allowed_content_types = frozenset(allowed_content_types)
        self._user_agent = user_agent

    async def validate(self, url: str) -> tuple[Target, str]:
        """Validate and pin without fetching (used by the Playwright request guard)."""
        target = check_url(url)
        return target, (await resolve_validated(target, self._resolver))[0]

    def _client(self) -> httpx.AsyncClient:
        transport = self._transport or httpx.AsyncHTTPTransport(retries=0)
        return httpx.AsyncClient(
            transport=transport,
            timeout=self._timeout,
            follow_redirects=False,
            trust_env=False,  # never route through env-configured proxies
        )

    async def get(
        self,
        url: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        allowed_content_types: Optional[Iterable[str]] = None,
        max_bytes: Optional[int] = None,
        accept_status: Sequence[int] = (200,),
        pin: Optional[tuple[str, str]] = None,
        follow_cross_host: bool = True,
    ) -> SafeResponse:
        """GET ``url``. ``pin=(host, ip)`` reuses an IP already validated for that host.
        With ``follow_cross_host=False`` a redirect to a different host raises
        CrossHostRedirect (same-host redirects are still followed)."""
        allowed = frozenset(allowed_content_types) if allowed_content_types else self._allowed_content_types
        limit = max_bytes or self._max_bytes
        base_headers = {"User-Agent": self._user_agent, **(headers or {})}
        redirects: List[str] = []
        current = url

        async with self._client() as client:
            while True:
                target = check_url(current)
                if pin is not None and pin[0] == target.host:
                    candidates = [pin[1]]
                else:
                    candidates = await resolve_validated(target, self._resolver)
                req_headers = {**base_headers, "Host": target.host}
                # Connect only to validated addresses; try the next one if one is unreachable.
                response = None
                for i, ip in enumerate(candidates):
                    request = client.build_request(
                        "GET",
                        pinned_url(target, ip),
                        headers=req_headers,
                        extensions={"sni_hostname": target.host},
                    )
                    try:
                        response = await client.send(request, stream=True)
                        break
                    except httpx.ConnectError:
                        if i == len(candidates) - 1:
                            raise
                assert response is not None
                try:
                    if response.status_code in REDIRECT_STATUSES:
                        if len(redirects) >= self._max_redirects:
                            raise FetchRejectedError(f"Exceeded {self._max_redirects} redirects.")
                        location = response.headers.get("location")
                        if not location:
                            raise FetchRejectedError("Redirect without a Location header.")
                        redirects.append(target.url)
                        current = urljoin(target.url, location)
                        if not follow_cross_host and urlsplit(current).hostname != target.host:
                            raise CrossHostRedirect(current, target.host)
                        base_headers = {
                            k: v for k, v in base_headers.items() if k.lower() not in _STRIP_ON_REDIRECT
                        }
                        continue

                    if response.status_code not in accept_status:
                        raise FetchRejectedError(f"Unexpected HTTP status {response.status_code}.")

                    content_type = response.headers.get("content-type", "")
                    media_type = content_type.split(";", 1)[0].strip().lower()
                    if media_type not in allowed:
                        raise FetchRejectedError(f"Content type '{media_type or 'missing'}' is not allowed.")

                    declared = response.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > limit:
                        raise FetchRejectedError(f"Content-Length {declared} exceeds {limit} bytes.")

                    chunks: List[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > limit:
                            raise FetchRejectedError(f"Response body exceeds {limit} bytes.")
                        chunks.append(chunk)

                    return SafeResponse(
                        url=url,
                        final_url=target.url,
                        host=target.host,
                        pinned_ip=ip,
                        status=response.status_code,
                        content_type=content_type,
                        headers=dict(response.headers),
                        body=b"".join(chunks),
                        redirects=redirects,
                    )
                finally:
                    await response.aclose()
