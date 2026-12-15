import socket
from unittest.mock import patch
import httpx

from app.core.safe_http import SafeHttpClient
import pytest

from app.research.web.fetcher import SSRFBlockedError, WebFetcher, resolve_and_validate_url


def _mock_getaddrinfo(ip: str):
    def _fn(host, port, family=0, type=0, proto=0, flags=0):
        fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(fam, socket.SOCK_STREAM, 6, "", (ip, port))]
    return _fn


@pytest.mark.asyncio
async def test_ssrf_blocks_cloud_metadata_link_local():
    with patch("socket.getaddrinfo", side_effect=_mock_getaddrinfo("169.254.169.254")):
        with pytest.raises(SSRFBlockedError, match="disallowed IP"):
            await resolve_and_validate_url("https://metadata.internal/latest/meta-data/", user_id="u1")


@pytest.mark.asyncio
async def test_ssrf_blocks_loopback_127_0_0_1():
    with patch("socket.getaddrinfo", side_effect=_mock_getaddrinfo("127.0.0.1")):
        with pytest.raises(SSRFBlockedError, match="disallowed IP"):
            await resolve_and_validate_url("https://localhost.evil.com/admin", user_id="u1")


@pytest.mark.asyncio
async def test_ssrf_blocks_rfc1918_private_ips():
    for private_ip in ("10.0.0.5", "192.168.1.10", "172.16.0.4"):
        with patch("socket.getaddrinfo", side_effect=_mock_getaddrinfo(private_ip)):
            with pytest.raises(SSRFBlockedError, match="disallowed IP"):
                await resolve_and_validate_url("https://internal.corp/secret", user_id="u1")


@pytest.mark.asyncio
async def test_ssrf_blocks_private_ip_in_redirect_target():
    def dns_side_effect(host, port, *args, **kwargs):
        if host == "public.ada.org":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.10.0.1", port))]

    sent = []

    def fake_transport(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        return httpx.Response(302, headers={"location": "https://internal.ada.org/admin"})

    fetcher = WebFetcher(safe_http=SafeHttpClient(transport=httpx.MockTransport(fake_transport)))
    with patch("socket.getaddrinfo", side_effect=dns_side_effect):
        with pytest.raises(SSRFBlockedError, match="disallowed IP"):
            await fetcher.fetch("https://public.ada.org/guidelines", user_id="u1")
    assert all(r.url.host == "93.184.216.34" for r in sent)  # nothing reached 10.10.0.1


@pytest.mark.asyncio
async def test_ssrf_dns_rebinding_cannot_switch_target():
    # A rebinding resolver: public on the first lookup, loopback afterwards.
    calls = {"n": 0}

    def rebinding_dns(host, port, *args, **kwargs):
        calls["n"] += 1
        ip = "93.184.216.34" if calls["n"] == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    sent = []

    def fake_transport(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        return httpx.Response(200, text="<html><main>ok</main></html>", headers={"content-type": "text/html"})

    fetcher = WebFetcher(safe_http=SafeHttpClient(transport=httpx.MockTransport(fake_transport)))
    with patch("socket.getaddrinfo", side_effect=rebinding_dns):
        await fetcher.fetch("https://rebind.attacker.com/page", user_id="u1")

    assert calls["n"] == 1  # resolved exactly once; robots.txt and page reuse the pinned IP
    assert [r.url.host for r in sent] == ["93.184.216.34", "93.184.216.34"]
    assert all(r.headers["host"] == "rebind.attacker.com" for r in sent)


@pytest.mark.asyncio
async def test_playwright_guard_aborts_requests_to_private_targets():
    class FakeRoute:
        def __init__(self, url):
            self.request = type("R", (), {"url": url})()
            self.outcome = None

        async def abort(self, reason):
            self.outcome = f"abort:{reason}"

        async def continue_(self):
            self.outcome = "continue"

    def dns(host, port, *args, **kwargs):
        ip = {"cdn.ada.org": "93.184.216.34"}.get(host, "169.254.169.254")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    fetcher = WebFetcher(safe_http=SafeHttpClient())
    routes = {u: FakeRoute(u) for u in [
        "https://cdn.ada.org/app.js",
        "https://metadata.attacker.com/latest/meta-data/",
        "http://cdn.ada.org/plain.js",
        "https://10.0.0.5/internal",
        "data:image/png;base64,AAAA",
    ]}
    with patch("socket.getaddrinfo", side_effect=dns):
        for route in routes.values():
            await fetcher._guard_browser_request(route)

    assert {u: r.outcome for u, r in routes.items()} == {
        "https://cdn.ada.org/app.js": "continue",
        "https://metadata.attacker.com/latest/meta-data/": "abort:blockedbyclient",
        "http://cdn.ada.org/plain.js": "abort:blockedbyclient",
        "https://10.0.0.5/internal": "abort:blockedbyclient",
        "data:image/png;base64,AAAA": "continue",
    }


@pytest.mark.asyncio
async def test_ssrf_allows_https_public_host():
    def public_dns(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    html_body = "<html><body><main><article>" + ("Dental guideline text. " * 300) + "</article></main></body></html>"

    def fake_transport(request: httpx.Request) -> httpx.Response:
        if "robots.txt" in str(request.url):
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        return httpx.Response(200, text=html_body, headers={"content-type": "text/html"})

    fetcher = WebFetcher(
        safe_http=SafeHttpClient(transport=httpx.MockTransport(fake_transport))
    )
    with patch("socket.getaddrinfo", side_effect=public_dns):
        page = await fetcher.fetch("https://www.ada.org/guidelines", user_id="u1")

    assert page.status == 200
    assert page.fetch_method == "httpx"
    assert "Dental guideline text." in page.raw_html
