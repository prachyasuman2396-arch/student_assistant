"""Phase 4.4: the web worker in the graph actually persists cards and uses Redis."""
from unittest.mock import AsyncMock, MagicMock

from langgraph.checkpoint.memory import MemorySaver

from app.graph.runtime import build_runtime, new_session
from app.research.web.cache import WebCache
from app.research.web.schemas import StoredEvidenceCard


def _card(i=0):
    return StoredEvidenceCard(card_id=f"c{i}", sub_query="Fluoride varnish for kids", claim="Varnish reduces caries.",
                              supporting_quote="reduces", source_url="https://medlineplus.gov/x",
                              source_domain="medlineplus.gov", card_embedding=[0.1] * 4)


def test_runtime_gives_the_web_worker_sessions_and_redis():
    redis = MagicMock()
    runtime = build_runtime(MemorySaver(), router=MagicMock(), research_service=MagicMock(), redis_client=redis)
    web = runtime.nodes.workers["web"]
    assert web.cache.session_factory is new_session
    assert web.cache.redis is redis and web.fetcher.redis is redis
    assert runtime.nodes.orchestrator.workers["web"] is web


async def test_store_cards_uses_its_own_session_and_closes_it():
    session = MagicMock(commit=AsyncMock(), close=AsyncMock())
    cache = WebCache(session_factory=lambda: session, embedder=MagicMock())
    await cache.store_cards([_card(0), _card(1)], user_id="u1", conversation_id="conv")
    assert session.add.call_count == 2
    session.commit.assert_awaited_once()
    session.close.assert_awaited_once()


async def test_repeated_sub_query_hits_the_card_cache_by_text():
    row = MagicMock(card_id="c0", sub_query="fluoride varnish for kids", claim="Varnish reduces caries.",
                    supporting_quote="reduces", source_url="https://medlineplus.gov/x", source_domain="medlineplus.gov",
                    source_publisher="MedlinePlus", source_credibility=8.0, content_type="article", published_at=None,
                    retrieved_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
                    confidence=0.9, corroborated=True, corroborated_with=["c1"], extraction_meta={})
    result = MagicMock()
    result.scalars.return_value.all.return_value = [row]
    session = MagicMock(execute=AsyncMock(return_value=result), close=AsyncMock())
    embedder = MagicMock(aembed_query=AsyncMock())
    cache = WebCache(session_factory=lambda: session, embedder=embedder)
    hits = await cache.lookup_semantic_cards(sub_query="  Fluoride varnish for KIDS ", user_id="u1")
    assert [h.card_id for h in hits] == ["c0"]
    embedder.aembed_query.assert_not_awaited()  # exact text match needs no embedding
    session.close.assert_awaited()
