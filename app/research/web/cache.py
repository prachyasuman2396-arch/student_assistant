import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.db.models.web_evidence_card import WebEvidenceCard
from app.documents.embedder import BgeM3Embedder
from app.rag.models import get_embedder
from app.research.web.observability import WEB_METRICS
from app.research.web.schemas import FetchedPage, StoredEvidenceCard


def ttl_for_content_type(content_type: str) -> int:
    if content_type == "news":
        return settings.WEB_CACHE_TTL_NEWS_S
    if content_type == "guideline":
        return settings.WEB_CACHE_TTL_GUIDELINE_S
    return settings.WEB_CACHE_TTL_FOUNDATIONAL_S


class WebCache:
    """
    Two-layer cache for Web Worker:
      1. URL-level fetch & rejection cache (Redis key `web:fetch:{sha256(url)}`, local fallback).
      2. Card-level semantic cache in pgvector (`web_evidence_cards`, scoped by user_id, cosine > 0.9).
    """

    def __init__(
        self,
        session: Optional[AsyncSession] = None,
        redis_client=None,
        embedder: Optional[BgeM3Embedder] = None,
    ):
        self.session = session
        self.redis = redis_client
        self.embedder = embedder or get_embedder()
        self._local_url_cache: Dict[str, Tuple[Dict[str, Any], float]] = {}

    @staticmethod
    def url_key(url: str) -> str:
        return f"web:fetch:{hashlib.sha256(url.encode('utf-8')).hexdigest()}"

    async def get_url_cache(self, url: str) -> Optional[Dict[str, Any]]:
        key = self.url_key(url)
        if self.redis is not None:
            try:
                raw = await self.redis.get(key)
                if raw:
                    return json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
            except Exception as e:
                logger.debug(f"Redis get_url_cache error: {e}")

        entry = self._local_url_cache.get(key)
        if entry and entry[1] > time.time():
            return entry[0]
        return None

    async def set_url_cache(
        self,
        url: str,
        payload: Dict[str, Any],
        ttl_seconds: int,
    ) -> None:
        key = self.url_key(url)
        self._local_url_cache[key] = (payload, time.time() + ttl_seconds)
        if self.redis is not None:
            try:
                await self.redis.set(key, json.dumps(payload), ex=ttl_seconds)
            except Exception as e:
                logger.debug(f"Redis set_url_cache error: {e}")

    async def cache_fetched_page(self, page: FetchedPage, content_type: str = "article") -> None:
        ttl = ttl_for_content_type(content_type)
        await self.set_url_cache(
            page.url,
            {
                "status": "ok",
                "content_hash": page.content_hash,
                "fetched_at": page.fetched_at.isoformat(),
                "ttl_seconds": ttl,
                "final_url": page.final_url,
                "raw_html": page.raw_html,
            },
            ttl_seconds=ttl,
        )

    async def cache_rejection(self, url: str, reason: str) -> None:
        await self.set_url_cache(
            url,
            {
                "status": "rejected",
                "reason": reason,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "ttl_seconds": 86400,
            },
            ttl_seconds=86400,
        )

    @traceable(name="web:cache_lookup", run_type="retriever")
    async def lookup_semantic_cards(
        self,
        sub_query: str,
        user_id: str,
        cosine_threshold: float = 0.90,
        ttl_seconds: int = settings.WEB_CACHE_TTL_GUIDELINE_S,
        limit: int = 10,
    ) -> List[StoredEvidenceCard]:
        WEB_METRICS.web_cache_lookups += 1
        if self.session is None or not user_id:
            return []

        q_vec = await self.embedder.aembed_query(sub_query)
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=ttl_seconds)
        cos_dist = WebEvidenceCard.card_embedding.cosine_distance(q_vec)

        stmt = (
            select(WebEvidenceCard, cos_dist.label("distance"))
            .where(
                and_(
                    WebEvidenceCard.user_id == user_id,
                    WebEvidenceCard.is_active.is_(True),
                    WebEvidenceCard.retrieved_at >= cutoff,
                    WebEvidenceCard.card_embedding.isnot(None),
                )
            )
            .order_by(cos_dist.asc())
            .limit(limit)
        )
        try:
            rows = (await self.session.execute(stmt)).all()
        except Exception as e:
            logger.debug(f"Semantic web card cache lookup error: {e}")
            return []

        hits: List[StoredEvidenceCard] = []
        for orm_card, dist in rows:
            sim = 1.0 - float(dist or 1.0)
            if sim > cosine_threshold:
                hits.append(
                    StoredEvidenceCard(
                        card_id=orm_card.card_id,
                        sub_query=orm_card.sub_query,
                        claim=orm_card.claim,
                        supporting_quote=orm_card.supporting_quote,
                        source_url=orm_card.source_url,
                        source_domain=orm_card.source_domain,
                        source_publisher=orm_card.source_publisher,
                        source_credibility=orm_card.source_credibility,
                        content_type=orm_card.content_type,
                        published_at=orm_card.published_at,
                        retrieved_at=orm_card.retrieved_at,
                        confidence=orm_card.confidence,
                        corroborated=orm_card.corroborated,
                        corroborated_with=orm_card.corroborated_with or [],
                        extraction_meta=orm_card.extraction_meta or {},
                    )
                )

        if hits:
            WEB_METRICS.web_cache_hits += 1
        return hits

    async def store_cards(
        self,
        cards: List[StoredEvidenceCard],
        user_id: str,
        conversation_id: Optional[str] = None,
    ) -> None:
        if self.session is None or not user_id or not cards:
            return
        for c in cards:
            self.session.add(
                WebEvidenceCard(
                    card_id=c.card_id,
                    user_id=user_id,
                    conversation_id=conversation_id or None,
                    sub_query=c.sub_query,
                    claim=c.claim,
                    supporting_quote=c.supporting_quote,
                    source_url=c.source_url,
                    source_domain=c.source_domain,
                    source_publisher=c.source_publisher,
                    source_credibility=c.source_credibility,
                    content_type=c.content_type,
                    published_at=c.published_at,
                    retrieved_at=c.retrieved_at,
                    confidence=c.confidence,
                    corroborated=c.corroborated,
                    corroborated_with=c.corroborated_with,
                    card_embedding=c.card_embedding,
                    extraction_meta=c.extraction_meta,
                    is_active=True,
                )
            )
        await self.session.commit()
