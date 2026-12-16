"""What a student can see and control about their memory, and retention (Phase 5.5).

Every function is scoped by user_id. Deletes are hard deletes: a student who deletes a memory
expects it gone, not deactivated. ``delete_all_user_memory`` covers every memory tier, the
archives, derived web evidence and the retired legacy tables ("delete my data").
"""
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple, Type

from sqlalchemy import and_, delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models.episodic_memory import EpisodicMemory
from app.db.models.memory.consolidation import ConsolidationJob
from app.db.models.memory.episodic import EpisodicEvent
from app.db.models.memory.legacy import LongTermMemory
from app.db.models.memory.procedural import ArchivedProceduralMemory, ProceduralMemory, ProceduralMemoryInvocation
from app.db.models.memory.semantic import (
    ArchivedSemanticMemory,
    SemanticMemory,
    SemanticMemoryEmbedding,
    SemanticMemoryRelation,
)
from app.db.models.web_evidence_card import WebEvidenceCard
from app.memory.validation import check_memory_text

# Order matters only for readability: rows hanging off these (embeddings, sources, steps,
# invocations) are removed by ON DELETE CASCADE.
USER_MEMORY_TABLES: List[Tuple[str, Any]] = [
    ("semantic_memory_relations", SemanticMemoryRelation),
    ("semantic_memories", SemanticMemory),
    ("archived_semantic_memories", ArchivedSemanticMemory),
    ("episodic_events", EpisodicEvent),
    ("procedural_memory_invocations", ProceduralMemoryInvocation),
    ("procedural_memories", ProceduralMemory),
    ("archived_procedural_memories", ArchivedProceduralMemory),
    ("consolidation_jobs", ConsolidationJob),
    ("web_evidence_cards", WebEvidenceCard),
    ("long_term_memories", LongTermMemory),  # retired legacy tier
    ("episodic_memories", EpisodicMemory),  # retired legacy tier
]

def _rowcount(result: Any) -> int:
    """Rows affected by a DELETE (CursorResult.rowcount; typed loosely by SQLAlchemy)."""
    return int(getattr(result, "rowcount", 0) or 0)


TIERS: Dict[str, Type[Any]] = {
    "semantic": SemanticMemory,
    "episodic": EpisodicEvent,
    "procedural": ProceduralMemory,
    "archived_semantic": ArchivedSemanticMemory,
    "archived_procedural": ArchivedProceduralMemory,
}


async def list_tier(session: AsyncSession, user_id: str, tier: str, limit: int = 100,
                    include_inactive: bool = False) -> List[Any]:
    model = TIERS[tier]
    stmt = select(model).where(model.user_id == user_id)
    if tier in ("semantic", "procedural") and not include_inactive:
        stmt = stmt.where(model.is_active.is_(True))
    order_col = getattr(model, "occurred_at", None) or getattr(model, "archived_at", None) or model.updated_at
    return list((await session.execute(stmt.order_by(order_col.desc()).limit(limit))).scalars().all())


async def delete_one(session: AsyncSession, user_id: str, tier: str, item_id: str) -> bool:
    model = TIERS[tier]
    res = await session.execute(delete(model).where(and_(model.id == item_id, model.user_id == user_id)))
    await session.commit()
    return bool(_rowcount(res))


async def update_semantic(session: AsyncSession, user_id: str, memory_id: str, embedder: Any,
                          content: Optional[str] = None, memory_type: Optional[str] = None) -> Optional[SemanticMemory]:
    mem = (await session.execute(
        select(SemanticMemory).where(and_(SemanticMemory.id == memory_id, SemanticMemory.user_id == user_id))
    )).scalar_one_or_none()
    if mem is None:
        return None
    if memory_type is not None:
        mem.memory_type = memory_type
    if content is not None:
        mem.content = check_memory_text(content)
        mem.content_summary = mem.content[:280]
        vec = await embedder.aembed_query(mem.content_summary)
        emb = await session.get(SemanticMemoryEmbedding, mem.id)
        if emb is None:
            session.add(SemanticMemoryEmbedding(memory_id=mem.id, embedding=vec, embedding_model=embedder.model_id))
        else:
            emb.embedding, emb.embedding_model = vec, embedder.model_id
    # A student's own edit is as good as an explicit statement.
    mem.confidence = max(mem.confidence, 0.9)
    mem.is_active = True
    await session.commit()
    return mem


async def delete_all_user_memory(session: AsyncSession, user_id: str) -> Dict[str, int]:
    """Hard-delete every memory tier, archive and derived record for ``user_id``."""
    counts: Dict[str, int] = {}
    for label, model in USER_MEMORY_TABLES:
        res = await session.execute(delete(model).where(model.user_id == user_id))
        counts[label] = _rowcount(res)
    await session.commit()
    return counts


async def apply_retention(session: AsyncSession, now: Optional[datetime] = None,
                          user_id: Optional[str] = None) -> Dict[str, int]:
    """Delete raw episodic events and archived memories past their retention period."""
    ref = now or datetime.now(timezone.utc)
    rules: List[Tuple[str, Any, Any, int]] = [
        ("episodic_events", EpisodicEvent, EpisodicEvent.occurred_at, settings.EPISODIC_EVENT_RETENTION_DAYS),
        ("archived_semantic_memories", ArchivedSemanticMemory, ArchivedSemanticMemory.archived_at,
         settings.MEMORY_ARCHIVE_RETENTION_DAYS),
        ("archived_procedural_memories", ArchivedProceduralMemory, ArchivedProceduralMemory.archived_at,
         settings.MEMORY_ARCHIVE_RETENTION_DAYS),
    ]
    counts: Dict[str, int] = {}
    for label, model, column, days in rules:
        stmt = delete(model).where(column < ref - timedelta(days=days))
        if user_id:
            stmt = stmt.where(model.user_id == user_id)  # type: ignore[attr-defined]
        counts[label] = _rowcount(await session.execute(stmt))
    await session.commit()
    return counts
