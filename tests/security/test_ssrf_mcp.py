"""SSRF: the MCP fetch_web_page tool must refuse internal targets before connecting.

Every URL here was accepted by the old MCPSecurityValidator.validate_url_safe and
then fetched with follow_redirects=True. With sockets disabled in unit tests, an
attempted connection surfaces as SocketBlockedError instead of a policy error.
"""
import pytest

from app.mcp.registry import MCPToolRegistry

BYPASS_URLS = [
    "http://2130706433:8000",          # decimal 127.0.0.1
    "http://0x7f000001/",              # hex 127.0.0.1
    "http://redis:6379",               # compose service name
    "http://db:5432",                  # compose service name
    "http://169.254.169.254.nip.io/",  # wildcard DNS to cloud metadata
    "https://2130706433/",
    "https://0x7f000001/",
    "https://0177.0.0.1/",             # octal
    "https://127.1/",                  # short form
    "https://[::ffff:127.0.0.1]/",     # IPv4-mapped IPv6
    "https://[::1]/",
    "https://100.64.0.1/",             # CGNAT
    "https://224.0.0.1/",              # multicast
    "https://0.0.0.0/",
    "https://user:pw@example.com/",    # userinfo
    "https://example.com:8443/",       # non-443 port
    "file:///etc/passwd",
    "gopher://example.com/",
]


@pytest.mark.parametrize("url", BYPASS_URLS)
async def test_mcp_fetch_web_page_blocks_before_connecting(url):
    registry = MCPToolRegistry()
    with pytest.raises(ValueError, match="(?i)ssrf"):
        await registry._handle_fetch_web_page({"url": url})


async def test_mcp_tool_failures_do_not_leak_internals():
    from unittest.mock import AsyncMock, patch

    from app.mcp.client import MCPClientManager
    from app.mcp.schemas import MCPToolCallRequest

    client = MCPClientManager()
    req = MCPToolCallRequest(tool_name="generate_quiz", arguments={"topic": "ATP", "num_questions": 1})
    boom = RuntimeError("asyncpg: password authentication failed for user postgres at 10.0.0.5")
    with patch.object(client.registry, "_handle_generate_quiz", AsyncMock(side_effect=boom)):
        res = await client.invoke_tool(request=req, user_id="student-1", session=AsyncMock())
    assert res.success is False
    assert "asyncpg" not in res.error and "10.0.0.5" not in res.error
    assert "request ID" in res.error


async def test_mcp_ssrf_refusal_is_reported_as_policy_violation():
    from unittest.mock import AsyncMock

    from app.mcp.client import MCPClientManager
    from app.mcp.schemas import MCPToolCallRequest

    client = MCPClientManager()
    req = MCPToolCallRequest(tool_name="fetch_web_page", arguments={"url": "https://169.254.169.254/latest/"})
    res = await client.invoke_tool(request=req, user_id="student-1", session=AsyncMock())
    assert res.success is False
    assert res.error.startswith("Security Policy Violation") and "169.254.169.254" in res.error
