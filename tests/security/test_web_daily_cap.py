"""The web worker's per-user daily cap lives in the shared counter store only."""
import pytest

from app.core.config import settings
from app.research.web.worker import WebDailyCapExceededError, WebWorker
from tests.fakes import DownCounterStore, InMemoryCounterStore


def make_worker(store):
    return WebWorker(
        router=object(), search_provider=object(), fetcher=object(), validator=object(),
        compressor=object(), corroborator=object(), cache=object(), query_planner=object(),
        counter_store=store,
    )


async def test_cap_applies_to_empty_user_id(monkeypatch):
    monkeypatch.setattr(settings, "WEB_WORKER_PER_USER_DAILY_CAP", 2)
    worker = make_worker(InMemoryCounterStore())
    await worker._check_and_increment_daily_cap("")
    await worker._check_and_increment_daily_cap("")
    with pytest.raises(WebDailyCapExceededError):
        await worker._check_and_increment_daily_cap("")


async def test_cap_is_shared_across_worker_instances(monkeypatch):
    monkeypatch.setattr(settings, "WEB_WORKER_PER_USER_DAILY_CAP", 2)
    store = InMemoryCounterStore()
    await make_worker(store)._check_and_increment_daily_cap("u1")
    await make_worker(store)._check_and_increment_daily_cap("u1")
    with pytest.raises(WebDailyCapExceededError):
        await make_worker(store)._check_and_increment_daily_cap("u1")


async def test_store_outage_fails_closed():
    from app.core.rate_limit import CounterStoreUnavailable

    with pytest.raises(CounterStoreUnavailable):
        await make_worker(DownCounterStore())._check_and_increment_daily_cap("u1")
