from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.db.models.web_evidence_card import WebEvidenceCard
from app.research.web.cache import WebCache
from app.research.web.schemas import FetchedPage


@pytest.mark.asyncio
async def test_url_fetch_cache_hit_and_rejection_cache():
    cache = WebCache()
    page = FetchedPage(
        url="https://www.ada.org/g1",
        final_url="https://www.ada.org/g1",
        status=200,
        raw_html="<html><body>cached</body></html>",
        content_hash="abc123",
    )
    await cache.cache_fetched_page(page, content_type="guideline")
    hit = await cache.get_url_cache("https://www.ada.org/g1")
    assert hit is not None
    assert hit["status"] == "ok"
    assert hit["ttl_seconds"] == 604800

    await cache.cache_rejection("https://bad.example/page", reason="syntactic_failed")
    rej = await cache.get_url_cache("https://bad.example/page")
    assert rej is not None
    assert rej["status"] == "rejected"
    assert rej["ttl_seconds"] == 86400


@pytest.mark.asyncio
async def test_semantic_card_cache_hit_returns_cached_cards():
    orm_card = WebEvidenceCard(
        card_id="card-1",
        user_id="user-1",
        sub_query="ADA caries guidelines",
        claim="ADA recommends fluoride varnish.",
        supporting_quote="ADA recommends fluoride varnish.",
        source_url="https://www.ada.org/caries",
        source_domain="www.ada.org",
        source_publisher="ADA",
        source_credibility=8.0,
        content_type="guideline",
        retrieved_at=datetime.now(timezone.utc),
        confidence=0.9,
        corroborated=True,
        corroborated_with=["card-2"],
        is_active=True,
    )
    mock_res = MagicMock()
    mock_res.all.return_value = [(orm_card, 0.04)]  # cosine = 0.96 > 0.90

    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(return_value=mock_res)

    cache = WebCache(session=mock_session)
    cards = await cache.lookup_semantic_cards("ADA caries guidelines", user_id="user-1")
    assert len(cards) == 1
    assert cards[0].card_id == "card-1"
    assert cards[0].corroborated is True
