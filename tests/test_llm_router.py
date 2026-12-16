import pytest
from unittest.mock import AsyncMock, MagicMock
from app.core.config import settings
from app.llm.circuit_breaker import CircuitBreaker
from app.llm.schemas import (
    TaskType,
    ComplexityLevel,
    Capability,
    ProviderName,
    LLMMessage,
    LLMResponse,
)
from app.llm.router import LLMRouter


def test_router_selects_groq_for_low_complexity(mock_router):
    selection = mock_router.select_provider(
        task_type=TaskType.TUTOR,
        complexity=ComplexityLevel.LOW,
    )
    assert selection.provider == ProviderName.GROQ
    assert selection.fallback_provider == ProviderName.GEMINI


def test_router_selects_fast_groq_for_classification(mock_router):
    selection = mock_router.select_provider(
        task_type=TaskType.CLASSIFICATION,
        complexity=ComplexityLevel.LOW,
    )
    assert selection.provider == ProviderName.GROQ


def test_router_selects_gemini_for_research_synthesis(mock_router):
    selection = mock_router.select_provider(
        task_type=TaskType.RESEARCH_SYNTHESIS,
        complexity=ComplexityLevel.HIGH,
        context_length=15000,
    )
    assert selection.provider == ProviderName.GEMINI
    assert selection.fallback_provider == ProviderName.GROQ


def test_router_selects_gemini_for_multimodal(mock_router):
    selection = mock_router.select_provider(
        task_type=TaskType.MULTIMODAL,
        required_capabilities=[Capability.MULTIMODAL],
    )
    assert selection.provider == ProviderName.GEMINI
    # Groq does not support multimodal, so fallback_provider must be None
    assert selection.fallback_provider is None


@pytest.mark.asyncio
async def test_router_fallback_execution_on_primary_failure(mock_groq_client, mock_gemini_client):
    # Groq fails with an error
    mock_groq_client.generate = AsyncMock(side_effect=RuntimeError("Groq 429 Rate Limit Exceeded"))
    router = LLMRouter(groq_client=mock_groq_client, gemini_client=mock_gemini_client)

    messages = [LLMMessage(role="user", content="Explain pulpitis.")]
    response = await router.execute_with_fallback(
        task_type=TaskType.TUTOR,
        messages=messages,
        complexity=ComplexityLevel.LOW,
    )

    # Should have called Groq, failed, then succeeded with Gemini
    assert mock_groq_client.generate.called
    assert mock_gemini_client.generate.called
    assert response.provider == ProviderName.GEMINI


@pytest.mark.asyncio
async def test_router_fails_gracefully_when_all_providers_fail(mock_groq_client, mock_gemini_client):
    mock_groq_client.generate = AsyncMock(side_effect=RuntimeError("Groq Down"))
    mock_gemini_client.generate = AsyncMock(side_effect=RuntimeError("Gemini Down"))
    router = LLMRouter(groq_client=mock_groq_client, gemini_client=mock_gemini_client)

    messages = [LLMMessage(role="user", content="Explain pulpitis.")]
    with pytest.raises(RuntimeError):
        await router.execute_with_fallback(
            task_type=TaskType.TUTOR,
            messages=messages,
            complexity=ComplexityLevel.LOW,
        )


@pytest.mark.asyncio
async def test_router_isolates_daily_quota_429_to_model_and_chains_fallbacks():
    """Reproduces the live outage: groq primary (120b) hits 429 RPD and gemini-flash-lite hits 503.
    Router must try gemini primary (3.8-flash) and keep groq fast model (20b) healthy."""
    class Quota429(Exception):
        status_code = 429

    class Unavailable503(Exception):
        status_code = 503

    async def groq_gen(**kwargs):
        if kwargs["model"] == settings.GROQ_MODEL:
            raise Quota429("Rate limit reached on requests per day (RPD): Limit 100, Used 100")
        return LLMResponse(content="from-groq-fast", provider=ProviderName.GROQ, model=kwargs["model"])

    async def gemini_gen(**kwargs):
        if kwargs["model"] == settings.GEMINI_FLASH_MODEL:
            raise Unavailable503("503 UNAVAILABLE high demand")
        return LLMResponse(content="from-gemini-main", provider=ProviderName.GEMINI, model=kwargs["model"])

    groq = MagicMock(provider_name=ProviderName.GROQ, generate=AsyncMock(side_effect=groq_gen))
    gemini = MagicMock(provider_name=ProviderName.GEMINI, generate=AsyncMock(side_effect=gemini_gen))
    router = LLMRouter(groq_client=groq, gemini_client=gemini, breaker=CircuitBreaker(failure_threshold=2, cooldown_seconds=30))

    msgs = [LLMMessage(role="user", content="Explain pulpitis.")]
    res1 = await router.execute_with_fallback(task_type=TaskType.TUTOR, messages=msgs, complexity=ComplexityLevel.LOW)
    assert res1.provider == ProviderName.GEMINI
    assert res1.model == settings.GEMINI_MODEL
    assert res1.content == "from-gemini-main"

    # 120b model breaker should now be open, while groq provider and 20b fast model remain healthy
    assert router.model_breaker.state(f"groq:{settings.GROQ_MODEL}") == "open"
    assert router.breaker.state("groq") == "closed"
    assert router._provider_health["groq"] is True

    # Next request should route directly away from exhausted 120b without calling it again
    selection = router.select_provider(task_type=TaskType.TUTOR, complexity=ComplexityLevel.LOW)
    assert selection.provider == ProviderName.GROQ
    assert selection.model == settings.GROQ_FAST_MODEL


@pytest.mark.asyncio
async def test_router_falls_back_to_groq_fast_model_when_all_gemini_models_are_down():
    class Quota429(Exception):
        status_code = 429

    class Unavailable503(Exception):
        status_code = 503

    async def groq_gen(**kwargs):
        if kwargs["model"] == settings.GROQ_MODEL:
            raise Quota429("Rate limit reached on requests per day (RPD): Limit 100, Used 100")
        return LLMResponse(content="from-groq-fast", provider=ProviderName.GROQ, model=kwargs["model"])

    gemini = MagicMock(
        provider_name=ProviderName.GEMINI,
        generate=AsyncMock(side_effect=Unavailable503("503 UNAVAILABLE")),
    )
    groq = MagicMock(provider_name=ProviderName.GROQ, generate=AsyncMock(side_effect=groq_gen))
    router = LLMRouter(groq_client=groq, gemini_client=gemini)

    res = await router.execute_with_fallback(
        task_type=TaskType.TUTOR,
        messages=[LLMMessage(role="user", content="Explain pulpitis.")],
        complexity=ComplexityLevel.LOW,
    )
    assert res.provider == ProviderName.GROQ
    assert res.model == settings.GROQ_FAST_MODEL
    assert res.content == "from-groq-fast"


@pytest.mark.asyncio
async def test_router_stream_falls_through_multi_model_chain():
    class Quota429(Exception):
        status_code = 429

    class Unavailable503(Exception):
        status_code = 503

    async def groq_stream(**kwargs):
        if kwargs["model"] == settings.GROQ_MODEL:
            raise Quota429("requests per day (RPD): Limit 100, Used 100")
        yield "groq-fast-"
        yield "ok"

    async def gemini_stream(**kwargs):
        raise Unavailable503("503 UNAVAILABLE")
        yield "never"

    groq = MagicMock(provider_name=ProviderName.GROQ, stream_generate=groq_stream)
    gemini = MagicMock(provider_name=ProviderName.GEMINI, stream_generate=gemini_stream)
    router = LLMRouter(groq_client=groq, gemini_client=gemini)

    chunks = [
        c async for c in router.stream_with_fallback(
            task_type=TaskType.TUTOR,
            messages=[LLMMessage(role="user", content="Hi")],
            complexity=ComplexityLevel.LOW,
        )
    ]
    assert "".join(c["token"] for c in chunks) == "groq-fast-ok"
    assert chunks[0]["model"] == settings.GROQ_FAST_MODEL


@pytest.mark.asyncio
async def test_multimodal_never_falls_back_to_groq():
    class Unavailable503(Exception):
        status_code = 503

    gemini = MagicMock(provider_name=ProviderName.GEMINI, generate=AsyncMock(side_effect=Unavailable503("503")))
    groq = MagicMock(provider_name=ProviderName.GROQ, generate=AsyncMock())
    router = LLMRouter(groq_client=groq, gemini_client=gemini)

    with pytest.raises(Unavailable503):
        await router.execute_with_fallback(
            task_type=TaskType.MULTIMODAL,
            messages=[LLMMessage(role="user", content="Analyze x-ray")],
            required_capabilities=[Capability.MULTIMODAL],
        )
    assert not groq.generate.called
