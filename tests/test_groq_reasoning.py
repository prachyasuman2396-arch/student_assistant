"""Found by the first live eval recording: Groq's gpt-oss models are reasoning models whose
hidden reasoning counts against the completion limit, so small caps (judge 400, memory
classifier 120) ran out before any JSON was written ('json_validate_failed')."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import settings
from app.llm.groq_client import GroqClient
from app.llm.schemas import LLMMessage


def _client():
    c = GroqClient(api_key="gsk_test")
    res = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
                          usage=SimpleNamespace(total_tokens=10, prompt_tokens=6, completion_tokens=4))
    api = MagicMock()
    api.chat.completions.create = AsyncMock(return_value=res)
    c._get_client = lambda: api  # type: ignore[method-assign]
    return c, api.chat.completions.create


@pytest.mark.parametrize("model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
async def test_reasoning_models_get_headroom_and_low_effort(model):
    c, create = _client()
    await c.generate([LLMMessage(role="user", content="x")], model=model, max_tokens=120, json_schema={"type": "object"})
    kw = create.await_args.kwargs
    assert kw["max_tokens"] == 120 + settings.GROQ_REASONING_TOKEN_HEADROOM
    assert kw["reasoning_effort"] == settings.GROQ_REASONING_EFFORT


async def test_other_models_are_unchanged():
    c, create = _client()
    await c.generate([LLMMessage(role="user", content="x")], model="llama-3.3-70b-versatile", max_tokens=120)
    kw = create.await_args.kwargs
    assert kw["max_tokens"] == 120 and "reasoning_effort" not in kw


def _rate_limited(message, retry_after=None):
    import httpx
    from groq import RateLimitError

    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    resp = httpx.Response(429, headers=headers, request=httpx.Request("POST", "https://api.groq.com/x"))
    return RateLimitError(message, response=resp, body=None)


async def test_daily_quota_429_is_not_retried():
    """Seen live: with gpt-oss-120b's daily quota used up, every call was retried 3 more times
    (~7 s) before falling back, so each answer waited on pointless retries."""
    c, create = _client()
    create.side_effect = _rate_limited("Rate limit reached ... on requests per day (RPD): Limit 100, Used 100")
    with pytest.raises(Exception):
        await c.generate([LLMMessage(role="user", content="x")], model="openai/gpt-oss-120b")
    assert create.await_count == 1


async def test_short_per_minute_429_is_still_retried():
    c, create = _client()
    ok = create.return_value
    create.side_effect = [_rate_limited("Rate limit reached ... requests per minute (RPM)", retry_after=1), ok]
    res = await c.generate([LLMMessage(role="user", content="x")], model="openai/gpt-oss-20b")
    assert res.content == "{}" and create.await_count == 2
