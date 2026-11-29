import socket
from unittest.mock import patch
import httpx
import pytest

from app.research.web.fetcher import RobotsDisallowedError, WebFetcher


def _public_dns(host, port, *args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


@pytest.mark.asyncio
async def test_robots_disallowed_path_is_skipped():
    def fake_transport(request: httpx.Request) -> httpx.Response:
        if "robots.txt" in str(request.url):
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/")
        return httpx.Response(200, text="<html><body><main>Secret</main></body></html>")

    fetcher = WebFetcher(
        http_client_factory=lambda pinned_ip, hostname, timeout: httpx.AsyncClient(
            transport=httpx.MockTransport(fake_transport)
        )
    )
    with patch("socket.getaddrinfo", side_effect=_public_dns):
        with pytest.raises(RobotsDisallowedError):
            await fetcher.fetch("https://www.ada.org/private/internal", user_id="u1")


@pytest.mark.asyncio
async def test_robots_allowed_path_fetched_and_cached_on_second_call():
    robots_calls = {"count": 0}
    html = "<html><body><main><article>" + ("Guideline paragraph. " * 300) + "</article></main></body></html>"

    def fake_transport(request: httpx.Request) -> httpx.Response:
        if "robots.txt" in str(request.url):
            robots_calls["count"] += 1
            return httpx.Response(200, text="User-agent: *\nAllow: /guidelines/")
        return httpx.Response(200, text=html)

    fetcher = WebFetcher(
        http_client_factory=lambda pinned_ip, hostname, timeout: httpx.AsyncClient(
            transport=httpx.MockTransport(fake_transport)
        )
    )
    with patch("socket.getaddrinfo", side_effect=_public_dns):
        p1 = await fetcher.fetch("https://www.ada.org/guidelines/a", user_id="u1")
        p2 = await fetcher.fetch("https://www.ada.org/guidelines/b", user_id="u1")

    assert p1.status == 200
    assert p2.status == 200
    assert robots_calls["count"] == 1  # Cached on second call
