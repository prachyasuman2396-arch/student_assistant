from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.db.models.user import User
from app.db.models.web_evidence_card import WebEvidenceCard
from app.db.session import get_db
from app.research.web.credibility import load_allowlists
from app.research.web.observability import WEB_METRICS, WEB_SECURITY_EVENTS

router = APIRouter(prefix="/web_research", tags=["Web Research Admin"])


@router.get("/cards")
async def list_web_evidence_cards(
    conversation_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    stmt = select(WebEvidenceCard).where(
        and_(WebEvidenceCard.user_id == current_user.id, WebEvidenceCard.is_active.is_(True))
    )
    if conversation_id:
        stmt = stmt.where(WebEvidenceCard.conversation_id == conversation_id)
    stmt = stmt.order_by(WebEvidenceCard.retrieved_at.desc()).limit(limit)
    rows = (await session.execute(stmt)).scalars().all()
    return [
        {
            "card_id": c.card_id,
            "user_id": c.user_id,
            "conversation_id": c.conversation_id,
            "sub_query": c.sub_query,
            "claim": c.claim,
            "supporting_quote": c.supporting_quote,
            "source_url": c.source_url,
            "source_domain": c.source_domain,
            "source_publisher": c.source_publisher,
            "source_credibility": c.source_credibility,
            "content_type": c.content_type,
            "corroborated": c.corroborated,
            "corroborated_with": c.corroborated_with or [],
            "retrieved_at": c.retrieved_at.isoformat() if c.retrieved_at else None,
        }
        for c in rows
    ]


@router.get("/credibility/domains")
async def list_credibility_domains(
    current_user: User = Depends(get_current_user),
):
    return load_allowlists()


@router.get("/security/events")
async def list_security_events(
    limit: int = Query(50, ge=1, le=500),
    current_user: User = Depends(get_current_user),
):
    user_events = [e for e in WEB_SECURITY_EVENTS if e.get("user_id") == current_user.id]
    return {
        "events": user_events[-limit:],
        "metrics": WEB_METRICS.snapshot(),
    }
