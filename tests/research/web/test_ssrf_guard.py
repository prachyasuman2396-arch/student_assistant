import socket
from unittest.mock import patch
import httpx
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

    def fake_transport(request: httpx.Request) -> httpx.Response:
        if "robots.txt" in str(request.url):
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        return httpx.Response(302, headers={"location": "https://10.10.0.1/internal"})

    def client_factory(pinned_ip, hostname, timeout):
        return httpx.AsyncClient(transport=httpx.MockTransport(fake_transport), follow_redirects=False)

    fetcher = WebFetcher(http_client_factory=client_factory)
    with patch("socket.getaddrinfo", side_effect=dns_side_effect):
        with pytest.raises(SSRFBlockedError, match="disallowed IP"):
            await fetcher.fetch("https://public.ada.org/guidelines", user_id="u1")


@pytest.mark.asyncio
async def test_ssrf_blocks_dns_rebinding_attempt():
    # First DNS lookup (robots) returns public IP; second lookup (actual fetch) rebinds to 127.0.0.1
    call_counter = {"n": 0}

    def rebinding_dns(host, port, *args, **kwargs):
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    def client_factory(pinned_ip, hostname, timeout):
        return httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<html>ok</html>"))
        )

    fetcher = WebFetcher(http_client_factory=client_factory)
    with patch("socket.getaddrinfo", side_effect=rebinding_dns):
        with pytest.raises(SSRFBlockedError, match="disallowed IP"):
            await fetcher.fetch("https://rebind.attacker.com/page", user_id="u1")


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
        http_client_factory=lambda pinned_ip, hostname, timeout: httpx.AsyncClient(
            transport=httpx.MockTransport(fake_transport)
        )
    )
    with patch("socket.getaddrinfo", side_effect=public_dns):
        page = await fetcher.fetch("https://www.ada.org/guidelines", user_id="u1")

    assert page.status == 200
    assert page.fetch_method == "httpx"
    assert "Dental guideline text." in page.raw_html
