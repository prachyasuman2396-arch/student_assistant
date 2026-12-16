"""Found by the first live eval recording: a Gemini call outside the orchestrator (planner or
aggregator synthesis) ran for 294 s, because nothing bounded a single LLM call and the Gemini
SDK never received GEMINI_TIMEOUT_SECONDS."""
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.config import settings
from app.llm.router import LLMRouter
from app.llm.schemas import ComplexityLevel, LLMMessage, LLMResponse, ProviderName, TaskType


def _client(provider, delay=0.0, content="ok"):
    c = MagicMock()
    c.provider_name = provider

    async def generate(**kwargs):
        await asyncio.sleep(delay)
        return LLMResponse(content=content, provider=provider, model=kwargs.get("model") or "m")

    c.generate = AsyncMock(side_effect=generate)
    return c


async def test_a_hung_provider_call_times_out_and_falls_back(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_TIMEOUT_SECONDS", 0.2)
    gemini = _client(ProviderName.GEMINI, delay=30)
    groq = _client(ProviderName.GROQ, content="from groq")
    router = LLMRouter(groq_client=groq, gemini_client=gemini)
    monkeypatch.setattr(settings, "ENABLE_GEMINI", True)
    t0 = time.perf_counter()
    res = await router.execute_with_fallback(task_type=TaskType.RESEARCH_SYNTHESIS, complexity=ComplexityLevel.HIGH,
                                             messages=[LLMMessage(role="user", content="x")])
    assert res.content == "from groq" and time.perf_counter() - t0 < 2


async def test_a_hung_stream_times_out_and_falls_back(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(settings, "ENABLE_GEMINI", True)

    async def hang(**kwargs):
        await asyncio.sleep(30)
        yield "never"

    async def quick(**kwargs):
        yield "from groq"

    gemini = MagicMock(provider_name=ProviderName.GEMINI, stream_generate=hang)
    groq = MagicMock(provider_name=ProviderName.GROQ, stream_generate=quick)
    router = LLMRouter(groq_client=groq, gemini_client=gemini)
    t0 = time.perf_counter()
    tokens = [c["token"] async for c in router.stream_with_fallback(
        task_type=TaskType.RESEARCH_SYNTHESIS, complexity=ComplexityLevel.HIGH, messages=[LLMMessage(role="user", content="x")])]
    assert tokens == ["from groq"] and time.perf_counter() - t0 < 2


def test_gemini_sdk_gets_the_configured_timeout():
    from app.llm.gemini_client import GeminiClient

    with patch("app.llm.gemini_client.genai.Client") as client_cls:
        GeminiClient(api_key="k", timeout=45)._get_client()
    http_options = client_cls.call_args.kwargs["http_options"]
    assert http_options.timeout == 45_000
