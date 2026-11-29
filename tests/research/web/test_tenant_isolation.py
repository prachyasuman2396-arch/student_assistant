from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import settings
from app.db.models.web_evidence_card import WebEvidenceCard
from app.research.web import worker as worker_mod
from app.research.web.cache import WebCache
from app.research.web.worker import WebDailyCapExceededError, WebWorker


@pytest.mark.asyncio
async def test_web_cache_tenant_isolation_between_users():
    orm_card_a = WebEvidenceCard(
        card_id="card-a-1",
        user_id="user-a",
        sub_query="ADA prophylaxis",
        claim="Amoxicillin is first-line for infective endocarditis prophylaxis.",
        supporting_quote="Amoxicillin 2g orally 30-60 min before procedure.",
        source_url="https://www.ada.org/guidelines/ie",
        source_domain="ada.org",
        source_publisher="American Dental Association",
        source_credibility=9.5,
        content_type="guideline",
        retrieved_at=datetime.now(timezone.utc),
        confidence=0.92,
        corroborated=True,
        corroborated_with=[],
        is_active=True,
    )

    # Simulate pgvector tenant-scoped SQL query filtering by WebEvidenceCard.user_id
    async def _mock_execute(stmt):
        compiled = stmt.compile()
        params = compiled.params
        queried_user_id = next((v for k, v in params.items() if "user_id" in k), None)
        res = MagicMock()
        if queried_user_id == "user-a":
            res.all.return_value = [(orm_card_a, 0.04)]
        else:
            res.all.return_value = []
        return res

    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(side_effect=_mock_execute)

    fake_embedder = MagicMock()
    fake_embedder.encode_query = MagicMock(return_value=([1.0, 0.0, 0.0], {}))

    cache = WebCache(session=mock_session, redis_client=None, embedder=fake_embedder)

    hit_a = await cache.lookup_semantic_cards("ADA prophylaxis", user_id="user-a")
    hit_b = await cache.lookup_semantic_cards("ADA prophylaxis", user_id="user-b")

    assert len(hit_a) == 1
    assert hit_a[0].card_id == "card-a-1"
    assert hit_b == []


@pytest.mark.asyncio
async def test_daily_cap_enforced_per_user(monkeypatch):
    monkeypatch.setattr(settings, "WEB_WORKER_PER_USER_DAILY_CAP", 2)
    worker_mod._DAILY_INVOCATIONS.clear()

    mock_search = MagicMock()
    mock_search.search = AsyncMock(return_value=[])
    mock_planner = MagicMock()
    mock_planner.plan = AsyncMock(return_value=["ada guidelines"])

    w = WebWorker(
        router=MagicMock(),
        search_provider=mock_search,
        query_planner=mock_planner,
        cache=WebCache(session=None, redis_client=None),
    )

    # User A can invoke twice
    await w.run("latest ADA guidelines", user_id="tenant-a", sub_queries=["ada guidelines"])
    await w.run("latest ADA guidelines", user_id="tenant-a", sub_queries=["ada guidelines"])

    # 3rd invocation for User A fails with HTTP 429 semantics
    with pytest.raises(WebDailyCapExceededError) as exc_info:
        await w.run("latest ADA guidelines", user_id="tenant-a", sub_queries=["ada guidelines"])
    assert exc_info.value.status_code == 429

    # User B still has full quota
    res_b = await w.run("latest ADA guidelines", user_id="tenant-b", sub_queries=["ada guidelines"])
    assert res_b.sub_queries == ["ada guidelines"]
