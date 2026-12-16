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
