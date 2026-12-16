import os
import sys

# Unit tests must never download models or call hub APIs. Set before any app import
# so huggingface_hub / transformers read the values at import time.
# Tests never read the developer's .env (it can enable guest chat, point at real Redis, hold keys).
os.environ["APP_ENV_FILE"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("LANGSMITH_TRACING", "false")
# Unit tests use the deterministic embedding/reranking backends (never the real models).
os.environ.setdefault("EMBED_BACKEND", "hash")
os.environ.setdefault("RERANK_BACKEND", "lexical")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--integration",
        action="store_true",
        default=False,
        help="Run tests marked 'integration' against real Postgres+pgvector and Redis.",
    )


@pytest.fixture(autouse=True)
def counter_store(request, monkeypatch):
    """Fresh in-memory rate-limit/budget store per unit test (real Redis in integration)."""
    if "integration" in request.keywords:
        # Real Redis, but a fresh client per test: pytest-asyncio gives each test its own event
        # loop, and a client cached from an earlier test holds connections of a closed loop.
        from app.core import rate_limit

        monkeypatch.setattr(rate_limit, "_store", None)
        yield None
        return
    from app.core import rate_limit
    from tests.fakes import InMemoryCounterStore

    store = InMemoryCounterStore()
    monkeypatch.setattr(rate_limit, "_store", store)
    yield store


def pytest_collection_modifyitems(config, items):
    run_integration = config.getoption("--integration")
    skip = pytest.mark.skip(reason="integration test: pass --integration with Postgres and Redis running")
    for item in items:
        if "integration" not in item.keywords:
            continue
        if run_integration:
            # Integration tests talk to real services, so they may open sockets.
            item.add_marker(pytest.mark.enable_socket)
        else:
            item.add_marker(skip)
from unittest.mock import AsyncMock, MagicMock
from app.llm.base import BaseLLMClient
from app.llm.schemas import LLMResponse, ProviderName
from app.llm.router import LLMRouter


@pytest.fixture
def mock_groq_client():
    client = MagicMock(spec=BaseLLMClient)
    client.provider_name = ProviderName.GROQ
    client.is_healthy = AsyncMock(return_value=True)
    client.generate = AsyncMock(
        return_value=LLMResponse(
            content="Mocked Groq Response: Dentin bonding involves acid etching.",
            provider=ProviderName.GROQ,
            model="llama-3.3-70b-versatile",
            tokens_used=42,
            latency_ms=120.0,
            finish_reason="stop",
        )
    )
    return client


@pytest.fixture
def mock_gemini_client():
    client = MagicMock(spec=BaseLLMClient)
    client.provider_name = ProviderName.GEMINI
    client.is_healthy = AsyncMock(return_value=True)
    client.generate = AsyncMock(
        return_value=LLMResponse(
            content="Mocked Gemini Response: Systematic synthesis of dental implants.",
            provider=ProviderName.GEMINI,
            model="gemini-1.5-pro",
            tokens_used=120,
            latency_ms=450.0,
            finish_reason="STOP",
        )
    )
    return client


@pytest.fixture
def mock_router(mock_groq_client, mock_gemini_client):
    router = LLMRouter(groq_client=mock_groq_client, gemini_client=mock_gemini_client)

    async def stream_via_execute(**kwargs):
        # The final answer is produced through the streaming path; tests script
        # execute_with_fallback, so stream whatever it returns as one token.
        res = await router.execute_with_fallback(**kwargs)
        yield {"token": res.content, "provider": res.provider.value, "model": res.model}

    router.stream_with_fallback = stream_via_execute  # type: ignore[method-assign]
    return router
