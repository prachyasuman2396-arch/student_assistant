from datetime import datetime
from typing import Any, Dict, Optional
from app.core.rate_limit import RateLimit
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.db.models.memory.consolidation import ConsolidationJob
from app.db.models.memory.episodic import EpisodicEvent
from app.db.models.memory.procedural import ProceduralMemory
from app.db.models.memory.semantic import SemanticMemory
from app.db.models.user import User
from app.db.session import get_db
from app.memory.consolidation.jobs import (
    run_archive_forgotten,
    run_episodic_to_semantic,
    run_flashcard_review_consolidation,
    run_knowledge_state_update,
    run_procedural_extraction,
    run_semantic_decay_and_dedup,
)

router = APIRouter(prefix="/memory", tags=["Normalized Memory"])


class RunConsolidationRequest(BaseModel):
    job_type: str


@router.get("/semantic")
async def list_semantic_memories(
    type: Optional[str] = Query(None, description="Filter by memory_type"),
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    stmt = select(SemanticMemory).where(
        and_(SemanticMemory.user_id == current_user.id, SemanticMemory.is_active.is_(True))
    )
    if type:
        stmt = stmt.where(SemanticMemory.memory_type == type)
    stmt = stmt.order_by(SemanticMemory.updated_at.desc()).limit(limit)
    rows = (await session.execute(stmt)).scalars().all()
    return [
        {
            "id": r.id,
            "user_id": r.user_id,
            "memory_type": r.memory_type,
            "content": r.content,
            "content_summary": r.content_summary,
            "confidence": r.confidence,
            "recall_count": r.recall_count,
            "is_active": r.is_active,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        }
        for r in rows
    ]


@router.get("/procedural")
async def list_procedural_memories(
    type: Optional[str] = Query(None, description="Filter by procedure_type"),
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    stmt = select(ProceduralMemory).where(
        and_(ProceduralMemory.user_id == current_user.id, ProceduralMemory.is_active.is_(True))
    )
    if type:
        stmt = stmt.where(ProceduralMemory.procedure_type == type)
    stmt = stmt.order_by(ProceduralMemory.success_rate.desc()).limit(limit)
    rows = (await session.execute(stmt)).scalars().all()
    return [
        {
            "id": r.id,
            "user_id": r.user_id,
            "procedure_type": r.procedure_type,
            "trigger": r.trigger,
            "action": r.action,
            "success_count": r.success_count,
            "failure_count": r.failure_count,
            "success_rate": r.success_rate,
            "is_active": r.is_active,
        }
        for r in rows
    ]


@router.get("/episodic")
async def list_episodic_events(
    since: Optional[datetime] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    stmt = select(EpisodicEvent).where(EpisodicEvent.user_id == current_user.id)
    if since:
        stmt = stmt.where(EpisodicEvent.occurred_at >= since)
    stmt = stmt.order_by(EpisodicEvent.occurred_at.desc()).limit(limit)
    rows = (await session.execute(stmt)).scalars().all()
    return [
        {
            "id": r.id,
            "user_id": r.user_id,
            "event_type": r.event_type,
            "payload": r.payload,
            "occurred_at": r.occurred_at.isoformat() if r.occurred_at else None,
            "conversation_id": r.conversation_id,
        }
        for r in rows
    ]


@router.get("/consolidation/status")
async def consolidation_status(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    stmt = (
        select(ConsolidationJob)
        .where(
            (ConsolidationJob.user_id == current_user.id) | (ConsolidationJob.user_id.is_(None))
        )
        .order_by(ConsolidationJob.started_at.desc())
        .limit(20)
    )
    rows = (await session.execute(stmt)).scalars().all()
    latest_by_type: Dict[str, Any] = {}
    for job in rows:
        if job.job_type not in latest_by_type:
            latest_by_type[job.job_type] = {
                "id": job.id,
                "status": job.status,
                "started_at": job.started_at.isoformat() if job.started_at else None,
                "completed_at": job.completed_at.isoformat() if job.completed_at else None,
                "input_count": job.input_count,
                "output_count": job.output_count,
                "error": job.error,
            }
    return {
        "latest_jobs": latest_by_type,
        "schedule_source": settings.CELERY_BEAT_SCHEDULE_PATH,
    }


@router.post(
    "/consolidation/run",
    dependencies=[Depends(RateLimit("consolidation", per_user="RATE_LIMIT_CONSOLIDATION_PER_HOUR_USER", window_seconds=3600))],
)
async def trigger_consolidation(
    req: RunConsolidationRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    dispatch = {
        "episodic_to_semantic": run_episodic_to_semantic,
        "semantic_decay_dedup": run_semantic_decay_and_dedup,
        "knowledge_state_update": run_knowledge_state_update,
        "procedural_extraction": run_procedural_extraction,
        "archive_forgotten": run_archive_forgotten,
        "flashcard_review_consolidation": run_flashcard_review_consolidation,
    }
    fn = dispatch.get(req.job_type)
    if not fn:
        raise HTTPException(status_code=400, detail=f"Unknown job_type '{req.job_type}'.")
    job = await fn(session=session, user_id=current_user.id)
    return {
        "id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "input_count": job.input_count,
        "output_count": job.output_count,
    }


@router.delete("/semantic/{memory_id}")
async def soft_delete_semantic_memory(
    memory_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    stmt = select(SemanticMemory).where(
        and_(SemanticMemory.id == memory_id, SemanticMemory.user_id == current_user.id)
    )
    mem = (await session.execute(stmt)).scalar_one_or_none()
    if not mem:
        raise HTTPException(status_code=404, detail="Semantic memory not found or access denied.")
    mem.is_active = False
    await session.commit()
    return {"status": "soft_deleted", "id": memory_id}


@router.delete("/procedural/{memory_id}")
async def soft_delete_procedural_memory(
    memory_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    stmt = select(ProceduralMemory).where(
        and_(ProceduralMemory.id == memory_id, ProceduralMemory.user_id == current_user.id)
    )
    mem = (await session.execute(stmt)).scalar_one_or_none()
    if not mem:
        raise HTTPException(status_code=404, detail="Procedural memory not found or access denied.")
    mem.is_active = False
    await session.commit()
    return {"status": "soft_deleted", "id": memory_id}
