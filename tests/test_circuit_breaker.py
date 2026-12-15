"""Phase 2.9: provider health is a time-based circuit breaker, not a flag stuck at False."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.llm.circuit_breaker import CircuitBreaker
from app.llm.router import LLMRouter
from app.llm.schemas import ComplexityLevel, LLMMessage, LLMResponse, ProviderName, TaskType


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Transient(Exception):
    status_code = 503


def test_opens_after_threshold_and_recovers_through_one_half_open_probe():
    clock = Clock()
    cb = CircuitBreaker(failure_threshold=3, cooldown_seconds=30, clock=clock)
    for _ in range(2):
        cb.record_failure("groq")
    assert cb.available("groq")  # below threshold
    cb.record_failure("groq")
    assert not cb.available("groq") and cb.state("groq") == "open"

    clock.now += 31
    assert cb.available("groq") and cb.state("groq") == "half_open"
    cb.begin("groq")                     # the probe
    assert not cb.available("groq")      # only one probe at a time
    cb.record_success("groq")
    assert cb.available("groq") and cb.state("groq") == "closed"


def test_failed_probe_reopens_for_another_cooldown():
    clock = Clock()
    cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=10, clock=clock)
    cb.record_failure("gemini")
    clock.now += 11
    cb.begin("gemini")
    cb.record_failure("gemini")
    assert cb.state("gemini") == "open"
    clock.now += 5
    assert not cb.available("gemini")
    clock.now += 6
    assert cb.available("gemini")


def _client(provider, side_effect):
    c = MagicMock()
    c.provider_name = provider
    c.generate = AsyncMock(side_effect=side_effect)
    return c


async def test_router_skips_an_open_provider_and_returns_to_it_after_cooldown():
    clock = Clock()
    ok = LLMResponse(content="ok", provider=ProviderName.GEMINI, model="g")
    groq = _client(ProviderName.GROQ, Transient("503"))
    gemini = _client(ProviderName.GEMINI, lambda **kw: ok)
    router = LLMRouter(groq_client=groq, gemini_client=gemini,
                       breaker=CircuitBreaker(failure_threshold=2, cooldown_seconds=30, clock=clock))
    msgs = [LLMMessage(role="user", content="hi")]

    for _ in range(2):  # groq fails, gemini fallback answers
        await router.execute_with_fallback(task_type=TaskType.CLASSIFICATION, messages=msgs,
                                           complexity=ComplexityLevel.LOW)
    assert groq.generate.await_count == 2

    await router.execute_with_fallback(task_type=TaskType.CLASSIFICATION, messages=msgs)
    assert groq.generate.await_count == 2  # open: not even tried

    clock.now += 31
    groq.generate.side_effect = lambda **kw: LLMResponse(content="back", provider=ProviderName.GROQ, model="q")
    res = await router.execute_with_fallback(task_type=TaskType.CLASSIFICATION, messages=msgs)
    assert res.content == "back" and router.breaker.state("groq") == "closed"


async def test_client_errors_do_not_open_the_breaker():
    class BadRequest(Exception):
        status_code = 400

    router = LLMRouter(groq_client=_client(ProviderName.GROQ, BadRequest("bad")),
                       gemini_client=_client(ProviderName.GEMINI, BadRequest("bad")),
                       breaker=CircuitBreaker(failure_threshold=1, cooldown_seconds=30))
    with pytest.raises(BadRequest):
        await router.execute_with_fallback(task_type=TaskType.CLASSIFICATION,
                                           messages=[LLMMessage(role="user", content="x")])
    assert router.breaker.state("groq") == "closed"
