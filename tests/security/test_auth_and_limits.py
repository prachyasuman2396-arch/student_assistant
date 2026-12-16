"""Authentication, rate limits, login lockout, password policy and cost ceilings."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_db
from app.core import limits
from app.core.budget import BudgetExceededError, request_budget
from app.core.config import settings
from app.core.rate_limit import get_counter_store
from app.core.security import create_access_token, get_password_hash
from app.db.models.user import User
from app.db.repositories.user_repo import UserRepository
from app.llm.router import LLMRouter
from app.llm.schemas import LLMMessage, LLMResponse, ProviderName, TaskType
from app.main import app
from tests.fakes import DownCounterStore

STRONG_PASSWORD = "correct horse battery staple"


@pytest.fixture
async def client():
    app.dependency_overrides[get_db] = lambda: AsyncMock()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()


def user(uid="u-1", email="alice@dental.edu", password=STRONG_PASSWORD):
    return User(id=uid, email=email, hashed_password=get_password_hash(password),
                full_name="Alice", academic_level="BDS", is_active=True)


def bearer(uid="u-1"):
    return {"Authorization": f"Bearer {create_access_token({'sub': uid})}"}


# --- Authentication -----------------------------------------------------------------

async def test_chat_requires_login_by_default(client):
    res = await client.post("/api/v1/chat", json={"message": "hi"})
    assert res.status_code == 401


async def test_chat_rejects_invalid_token(client):
    res = await client.post("/api/v1/chat", json={"message": "hi"}, headers={"Authorization": "Bearer junk"})
    assert res.status_code == 401


async def test_guest_mode_is_an_explicit_flag(monkeypatch):
    from app.api.dependencies import get_chat_user

    monkeypatch.setattr(settings, "GUEST_CHAT_ENABLED", True)
    assert await get_chat_user(user=None) is None
    monkeypatch.setattr(settings, "GUEST_CHAT_ENABLED", False)
    with pytest.raises(Exception) as exc:
        await get_chat_user(user=None)
    assert exc.value.status_code == 401


# --- Rate limits ----------------------------------------------------------------------

async def test_chat_per_user_rate_limit_runs_before_any_work(client, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_CHAT_PER_MINUTE_USER", 2)
    u = user()
    with patch.object(UserRepository, "get_by_id", AsyncMock(return_value=u)), \
         patch("app.api.v1.chat.ConversationRepository") as conv_repo:
        conv_repo.side_effect = RuntimeError("chat work must not start when rate limited")
        codes = [(await client.post("/api/v1/chat", json={"message": "q"}, headers=bearer())).status_code
                 for _ in range(3)]
    assert codes[2] == 429
    # The first two got past the limiter; no graph runtime in unit tests -> 503.
    assert codes[:2] == [503, 503]


async def test_guest_chat_has_tight_ip_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "GUEST_CHAT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_GUEST_CHAT_PER_HOUR_IP", 1)
    first = await client.post("/api/v1/chat", json={"message": "q"})  # passes the limiter (503: no runtime)
    second = await client.post("/api/v1/chat", json={"message": "q"})
    assert first.status_code != 429 and second.status_code == 429
    assert "retry-after" in second.headers
    # Guests are told why and what to do, not just "slow down" (seen live after 10 questions).
    detail = second.json()["detail"]
    assert "sign in" in detail.lower() and "1 questions per hour" in detail


async def test_daily_token_budget_blocks_chat(client, counter_store, monkeypatch):
    monkeypatch.setattr(settings, "USER_DAILY_TOKEN_BUDGET", 1000)
    from app.core.rate_limit import charge_daily_tokens

    await charge_daily_tokens(counter_store, "user:u-1", 1000)
    with patch.object(UserRepository, "get_by_id", AsyncMock(return_value=user())):
        res = await client.post("/api/v1/chat", json={"message": "q"}, headers=bearer())
    assert res.status_code == 429 and "limit" in res.json()["detail"]


@pytest.mark.parametrize("path,method", [
    ("/api/v1/study/quiz", "post"),
    ("/api/v1/mcp/tools", "get"),
    ("/api/v1/web_research/cards", "get"),
])
async def test_expensive_routers_are_rate_limited(client, monkeypatch, path, method):
    monkeypatch.setattr(settings, "RATE_LIMIT_CHAT_PER_MINUTE_IP", 1)  # shared per-IP ceiling
    first = await getattr(client, method)(path, headers=bearer())
    second = await getattr(client, method)(path, headers=bearer())
    assert first.status_code != 429, (path, first.status_code)
    assert second.status_code == 429, (path, second.status_code)


async def test_limiter_fails_closed_when_store_is_down(client):
    app.dependency_overrides[get_counter_store] = lambda: DownCounterStore()
    res = await client.post("/api/v1/auth/login", json={"email": "a@b.co", "password": "x" * 12})
    assert res.status_code == 503


# --- Login throttling and password policy -----------------------------------------------

async def test_login_lockout_after_repeated_failures(client, monkeypatch):
    monkeypatch.setattr(settings, "LOGIN_MAX_FAILURES", 3)
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MINUTE_IP", 1000)
    u = user()
    with patch.object(UserRepository, "get_by_email", AsyncMock(return_value=u)):
        bad = [(await client.post("/api/v1/auth/login", json={"email": u.email, "password": "wrong-password!"})).status_code
               for _ in range(3)]
        locked = await client.post("/api/v1/auth/login", json={"email": u.email, "password": STRONG_PASSWORD})
    assert bad == [401, 401, 401]
    assert locked.status_code == 429  # even the right password is refused while locked


async def test_successful_login_resets_failures(client, monkeypatch):
    monkeypatch.setattr(settings, "LOGIN_MAX_FAILURES", 2)
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MINUTE_IP", 1000)
    u = user()
    with patch.object(UserRepository, "get_by_email", AsyncMock(return_value=u)):
        await client.post("/api/v1/auth/login", json={"email": u.email, "password": "wrong-password!"})
        ok = await client.post("/api/v1/auth/login", json={"email": u.email, "password": STRONG_PASSWORD})
        again = await client.post("/api/v1/auth/login", json={"email": u.email, "password": "wrong-password!"})
    assert ok.status_code == 200 and again.status_code == 401


async def test_auth_ip_rate_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MINUTE_IP", 2)
    with patch.object(UserRepository, "get_by_email", AsyncMock(return_value=None)):
        codes = [(await client.post("/api/v1/auth/login",
                                    json={"email": f"x{i}@b.co", "password": "x" * 12})).status_code for i in range(3)]
    assert codes == [401, 401, 429]


@pytest.mark.parametrize("password", [
    "short", "password1234", "aaaaaaaaaaaaaaaa", "alice-secret-pass", "é" * 40,
])
async def test_register_rejects_weak_passwords(client, password):
    res = await client.post("/api/v1/auth/register", json={"email": "alice@dental.edu", "password": password})
    assert res.status_code == 422


# --- Cost ceilings ---------------------------------------------------------------------

@pytest.mark.parametrize("fn,maximum", [
    (limits.mcq_count, "MAX_MCQ_COUNT"),
    (limits.flashcard_count, "MAX_FLASHCARD_COUNT"),
    (limits.retrieval_top_k, "MAX_RETRIEVAL_TOP_K"),
    (limits.research_results, "MAX_RESEARCH_RESULTS"),
])
@pytest.mark.parametrize("value", [10_000, -5, "999", "lots", None, 3.9])
def test_llm_chosen_sizes_are_clamped(fn, maximum, value):
    assert 1 <= fn(value) <= getattr(settings, maximum)


def test_web_sub_queries_are_capped():
    assert len(limits.web_sub_queries([f"q{i}" for i in range(50)])) == settings.MAX_WEB_SUB_QUERIES
    assert limits.web_sub_queries([]) is None


async def test_research_worker_clamps_plan_value():
    from app.graph.state import Task
    from app.graph.workers.research_worker import ResearchWorker

    service = MagicMock()
    service.search_literature = AsyncMock(return_value=[])
    task = Task(task_id="T1", worker="research", description="d", expected_output="e",
                input_mapping={"query": "caries", "max_results": 5000})
    await ResearchWorker(research_service=service).execute(task, {})
    assert service.search_literature.await_args.kwargs["max_results"] == settings.MAX_RESEARCH_RESULTS


def _router(tokens_used):
    client = MagicMock()
    client.provider_name = ProviderName.GROQ
    client.generate = AsyncMock(return_value=LLMResponse(
        content="x", provider=ProviderName.GROQ, model="m", tokens_used=tokens_used,
        latency_ms=1.0, finish_reason="stop"))
    return LLMRouter(groq_client=client, gemini_client=client), client


async def test_request_token_budget_stops_further_llm_calls():
    router, client = _router(tokens_used=80)
    msgs = [LLMMessage(role="user", content="hi")]
    with request_budget(100) as budget:
        await router.execute_with_fallback(task_type=TaskType.TUTOR, messages=msgs)
        await router.execute_with_fallback(task_type=TaskType.TUTOR, messages=msgs)
        assert budget.used == 160
        with pytest.raises(BudgetExceededError):
            await router.execute_with_fallback(task_type=TaskType.TUTOR, messages=msgs)
    assert client.generate.await_count == 2  # the third call never reached a provider


async def test_output_tokens_capped_by_setting_and_remaining_budget():
    router, client = _router(tokens_used=10)
    msgs = [LLMMessage(role="user", content="hi")]
    await router.execute_with_fallback(task_type=TaskType.TUTOR, messages=msgs, max_tokens=10**9)
    assert client.generate.await_args.kwargs["max_tokens"] == settings.LLM_MAX_OUTPUT_TOKENS_PER_CALL
    with request_budget(50):
        await router.execute_with_fallback(task_type=TaskType.TUTOR, messages=msgs, max_tokens=4000)
    assert client.generate.await_args.kwargs["max_tokens"] == 50
