"""Web evidence cards land in Postgres and the URL cache in Redis (real services)."""
import os
import uuid

import pytest
import redis.asyncio as redis
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.models.user import User
from app.db.models.web_evidence_card import WebEvidenceCard
from app.research.web.cache import WebCache
from app.research.web.schemas import FetchedPage, StoredEvidenceCard

pytestmark = pytest.mark.integration


@pytest.fixture
async def services():
    engine = create_async_engine(settings.DATABASE_URL)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    client = redis.from_url(os.environ.get("REDIS_URL", settings.REDIS_URL))
    user_id = str(uuid.uuid4())
    async with maker() as s:
        s.add(User(id=user_id, email=f"web-{user_id}@test.invalid", hashed_password="x", full_name="W"))
        await s.commit()
    yield {"maker": maker, "redis": client, "user_id": user_id}
    async with maker() as s:
        await s.execute(delete(User).where(User.id == user_id))
        await s.commit()
    await client.aclose()
    await engine.dispose()


def _card(i, sub_query):
    vec = [0.0] * 1024
    vec[i] = 1.0
    return StoredEvidenceCard(card_id=str(uuid.uuid4()), sub_query=sub_query, claim=f"Claim {i}",
                              supporting_quote="quote", source_url=f"https://medlineplus.gov/{i}",
                              source_domain="medlineplus.gov", corroborated=i == 0, card_embedding=vec)


async def test_cards_are_stored_and_found_again_for_the_same_sub_query(services):
    cache = WebCache(session_factory=services["maker"], redis_client=services["redis"])
    uid = services["user_id"]
    await cache.store_cards([_card(0, "Fluoride varnish for kids"), _card(1, "Fluoride varnish for kids")],
                            user_id=uid, conversation_id=None)
    async with services["maker"]() as s:
        stored = await s.scalar(select(func.count()).select_from(WebEvidenceCard).where(WebEvidenceCard.user_id == uid))
    assert stored == 2

    hits = await cache.lookup_semantic_cards(sub_query="fluoride  varnish for KIDS", user_id=uid)
    assert {h.claim for h in hits} == {"Claim 0", "Claim 1"}
    assert await cache.lookup_semantic_cards(sub_query="fluoride varnish for kids", user_id="someone-else") == []


async def test_url_cache_round_trips_through_redis(services):
    url = f"https://medlineplus.gov/{uuid.uuid4()}"
    page = FetchedPage(url=url, final_url=url, status=200, raw_html="<html><body>x</body></html>", content_hash="h")
    await WebCache(redis_client=services["redis"]).cache_fetched_page(page, content_type="article")
    fresh_process_cache = WebCache(redis_client=services["redis"])  # no local copy: must come from Redis
    cached = await fresh_process_cache.get_url_cache(url)
    assert cached and cached["status"] == "ok" and cached["final_url"] == url
    await services["redis"].delete(WebCache.url_key(url))
