"""Behavior of the single hardened outbound HTTP client (app.core.safe_http)."""
import httpx
import pytest

from app.core.safe_http import (
    FetchRejectedError,
    SafeHttpClient,
    SSRFBlockedError,
    is_ip_disallowed,
)

PUBLIC_IP = "93.184.216.34"
HTML = {"content-type": "text/html; charset=utf-8"}


def resolver_for(table):
    calls = []

    async def resolve(host, port):
        calls.append(host)
        value = table[host]
        return value(len(calls)) if callable(value) else list(value)

    resolve.calls = calls
    return resolve


def recording_transport(handler):
    seen = []

    def _handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    transport = httpx.MockTransport(_handle)
    transport.seen = seen
    return transport


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.0.1", "169.254.169.254",
        "100.64.0.1", "224.0.0.1", "0.0.0.0", "255.255.255.255", "198.18.0.1",
        "::1", "::", "fd00::1", "fe80::1", "ff02::1",
        "::ffff:127.0.0.1", "::ffff:169.254.169.254", "2002:7f00:1::",  # mapped, 6to4
        "64:ff9b::a9fe:a9fe",  # NAT64 of 169.254.169.254
        "not-an-ip",
    ],
)
def test_disallowed_ips(ip):
    assert is_ip_disallowed(ip) is True


@pytest.mark.parametrize("ip", [PUBLIC_IP, "1.1.1.1", "2606:4700:4700::1111"])
def test_public_ips_allowed(ip):
    assert is_ip_disallowed(ip) is False


@pytest.mark.parametrize(
    "host,ip",
    [
        ("redis", "172.18.0.3"),                  # compose service names resolve privately
        ("db", "172.18.0.2"),
        ("169.254.169.254.nip.io", "169.254.169.254"),
        ("rebind.example", "127.0.0.1"),
        ("v6.example", "::ffff:10.0.0.1"),
    ],
)
async def test_hostnames_resolving_to_internal_ips_are_blocked(host, ip):
    transport = recording_transport(lambda r: httpx.Response(200, headers=HTML, text="x"))
    client = SafeHttpClient(resolver=resolver_for({host: [ip]}), transport=transport)
    with pytest.raises(SSRFBlockedError):
        await client.get(f"https://{host}/")
    assert transport.seen == []


async def test_any_private_answer_blocks_even_if_first_is_public():
    client = SafeHttpClient(resolver=resolver_for({"mixed.example": [PUBLIC_IP, "10.0.0.1"]}))
    with pytest.raises(SSRFBlockedError):
        await client.get("https://mixed.example/")


async def test_connection_is_pinned_to_validated_ip_with_real_sni_and_host():
    transport = recording_transport(lambda r: httpx.Response(200, headers=HTML, text="<p>ok</p>"))
    client = SafeHttpClient(resolver=resolver_for({"www.ada.org": [PUBLIC_IP]}), transport=transport)

    resp = await client.get("https://www.ada.org/guidelines?x=1")

    (request,) = transport.seen
    assert request.url.host == PUBLIC_IP
    assert request.url.path == "/guidelines" and request.url.query == b"x=1"
    assert request.headers["host"] == "www.ada.org"
    assert request.extensions["sni_hostname"] == "www.ada.org"
    assert resp.final_url == "https://www.ada.org/guidelines?x=1"
    assert resp.pinned_ip == PUBLIC_IP and resp.text == "<p>ok</p>"


async def test_dns_is_resolved_once_per_hop_so_rebinding_cannot_switch_target():
    # A rebinding resolver: public on first answer, loopback afterwards.
    resolver = resolver_for({"rebind.example": lambda n: [PUBLIC_IP] if n == 1 else ["127.0.0.1"]})
    transport = recording_transport(lambda r: httpx.Response(200, headers=HTML, text="ok"))
    client = SafeHttpClient(resolver=resolver, transport=transport)

    await client.get("https://rebind.example/")

    assert resolver.calls == ["rebind.example"]
    assert transport.seen[0].url.host == PUBLIC_IP


@pytest.mark.parametrize(
    "location",
    [
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/",
        "http://www.ada.org/plain-http",
        "https://internal.example/",
        "https://www.ada.org:8080/",
    ],
)
async def test_redirect_targets_are_revalidated(location):
    def handler(request):
        return httpx.Response(302, headers={"location": location})

    transport = recording_transport(handler)
    resolver = resolver_for({"www.ada.org": [PUBLIC_IP], "internal.example": ["10.0.0.7"]})
    client = SafeHttpClient(resolver=resolver, transport=transport)

    with pytest.raises(SSRFBlockedError):
        await client.get("https://www.ada.org/start")
    assert len(transport.seen) == 1  # nothing was sent to the redirect target


async def test_redirect_to_public_host_is_followed_and_pinned_again():
    other_ip = "151.101.1.1"

    def handler(request):
        if request.headers["host"] == "www.ada.org":
            return httpx.Response(301, headers={"location": "https://cdn.ada.org/page"})
        return httpx.Response(200, headers=HTML, text="final")

    transport = recording_transport(handler)
    resolver = resolver_for({"www.ada.org": [PUBLIC_IP], "cdn.ada.org": [other_ip]})
    client = SafeHttpClient(resolver=resolver, transport=transport)

    resp = await client.get("https://www.ada.org/start", headers={"Authorization": "secret"})

    assert resp.final_url == "https://cdn.ada.org/page" and resp.text == "final"
    assert [r.url.host for r in transport.seen] == [PUBLIC_IP, other_ip]
    assert "authorization" not in transport.seen[1].headers


async def test_redirect_limit():
    transport = recording_transport(lambda r: httpx.Response(302, headers={"location": "/again"}))
    client = SafeHttpClient(
        resolver=resolver_for({"loop.example": [PUBLIC_IP]}), transport=transport, max_redirects=3
    )
    with pytest.raises(FetchRejectedError, match="redirects"):
        await client.get("https://loop.example/")
    assert len(transport.seen) == 4


async def test_body_size_cap_while_streaming():
    big = b"a" * 5000
    transport = recording_transport(lambda r: httpx.Response(200, headers=HTML, content=big))
    client = SafeHttpClient(
        resolver=resolver_for({"big.example": [PUBLIC_IP]}), transport=transport, max_bytes=1000
    )
    with pytest.raises(FetchRejectedError, match="exceeds"):
        await client.get("https://big.example/")


@pytest.mark.parametrize("ctype", ["application/octet-stream", "image/svg+xml", "application/pdf", ""])
async def test_content_type_allowlist(ctype):
    headers = {"content-type": ctype} if ctype else {}
    transport = recording_transport(lambda r: httpx.Response(200, headers=headers, content=b"x"))
    client = SafeHttpClient(resolver=resolver_for({"t.example": [PUBLIC_IP]}), transport=transport)
    with pytest.raises(FetchRejectedError, match="Content type"):
        await client.get("https://t.example/")


async def test_dns_failure_is_a_policy_error():
    async def failing(host, port):
        raise OSError("nxdomain")

    with pytest.raises(SSRFBlockedError, match="DNS"):
        await SafeHttpClient(resolver=failing).get("https://nope.example/")


async def test_unreachable_first_address_falls_back_to_next_validated_one():
    second = "151.101.1.1"

    def handler(request):
        if request.url.host == PUBLIC_IP:
            raise httpx.ConnectError("unreachable", request=request)
        return httpx.Response(200, headers=HTML, text="ok")

    transport = recording_transport(handler)
    client = SafeHttpClient(resolver=resolver_for({"multi.example": [PUBLIC_IP, second]}), transport=transport)
    resp = await client.get("https://multi.example/")
    assert resp.text == "ok"
    assert [r.url.host for r in transport.seen] == [PUBLIC_IP, second]
