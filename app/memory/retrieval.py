from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.db.models.memory.episodic import EpisodicEvent, EpisodicEventEmbedding
from app.db.models.memory.procedural import ProceduralMemory, ProceduralMemoryEmbedding
from app.db.models.memory.semantic import SemanticMemory, SemanticMemoryEmbedding
from app.documents.embedder import BgeM3Embedder
from app.rag.models import get_embedder


class MemoryContext(BaseModel):
    semantic_memories: List[Dict[str, Any]] = Field(default_factory=list)
    episodic_memories: List[Dict[str, Any]] = Field(default_factory=list)
    procedural_memories: List[Dict[str, Any]] = Field(default_factory=list)


class NormalizedMemoryRetriever:
    """
    Retrieves active semantic and procedural memories for a tenant `user_id`
    using BAAI/bge-m3 cosine similarity (top-k=5 each), boosted by recall_count & recency.
    """

    def __init__(self, session: AsyncSession, embedder: Optional[BgeM3Embedder] = None):
        self.session = session
        self.embedder = embedder or get_embedder()

    @traceable(name="memory:normalized_retrieve", run_type="retriever")
    async def retrieve(
        self,
        user_id: str,
        query: str,
        top_k: int = settings.MEMORY_RETRIEVAL_TOPK,
    ) -> MemoryContext:
        if not user_id:
            return MemoryContext()

        q_vec = await self.embedder.aembed_query(query or "study context")
        now = datetime.now(timezone.utc)

        # 1. Semantic memories by cosine distance (strictly tenant-isolated & active)
        sem_dist = SemanticMemoryEmbedding.embedding.cosine_distance(q_vec)
        sem_stmt = (
            select(SemanticMemory, sem_dist.label("distance"))
            .join(SemanticMemoryEmbedding, SemanticMemoryEmbedding.memory_id == SemanticMemory.id)
            .where(and_(
                SemanticMemory.user_id == user_id,
                SemanticMemory.is_active.is_(True),
                # Never compare vectors from different embedding models.
                SemanticMemoryEmbedding.embedding_model == self.embedder.model_id,
            ))
            .order_by(sem_dist.asc())
            .limit(top_k * 2)
        )

        semantic_out: List[Dict[str, Any]] = []
        sem_rows = (await self.session.execute(sem_stmt)).all()
        scored_sem = []
        for mem, dist in sem_rows:
            cos_sim = max(0.0, 1.0 - float(dist if dist is not None else 1.0))
            if cos_sim < settings.MEMORY_MIN_SIMILARITY:
                continue  # unrelated memories are neither returned nor counted as recalled
            recall_boost = min(0.15, (mem.recall_count or 0) * 0.02)
            scored_sem.append((cos_sim + recall_boost, mem))
        scored_sem.sort(key=lambda x: x[0], reverse=True)
        for sc, mem in scored_sem[:top_k]:
            # Only memories actually used count as recalled (recall protects from decay).
            mem.recall_count += 1
            mem.last_recalled_at = now
            semantic_out.append({
                "id": mem.id,
                "memory_type": mem.memory_type,
                "content": mem.content,
                "content_summary": mem.content_summary,
                "confidence": mem.confidence,
                "recall_count": mem.recall_count,
                "score": round(sc, 4),
            })

        # 2. Past learning events similar to the query (quiz attempts, sessions, reviews).
        ep_dist = EpisodicEventEmbedding.embedding.cosine_distance(q_vec)
        ep_stmt = (
            select(EpisodicEvent, ep_dist.label("distance"))
            .join(EpisodicEventEmbedding, EpisodicEventEmbedding.event_id == EpisodicEvent.id)
            .where(EpisodicEvent.user_id == user_id)
            .order_by(ep_dist.asc())
            .limit(3)
        )
        episodic_out: List[Dict[str, Any]] = []
        for ev, dist in (await self.session.execute(ep_stmt)).all():
            if 1.0 - float(dist if dist is not None else 1.0) < settings.MEMORY_MIN_SIMILARITY:
                continue
            payload = ev.payload or {}
            episodic_out.append({
                "id": ev.id,
                "event_type": ev.event_type,
                "summary": str(payload.get("summary") or payload.get("query") or "")[:300],
                "occurred_at": ev.occurred_at.isoformat() if ev.occurred_at else None,
            })

        # 3. Procedural memories by cosine distance (strictly tenant-isolated & active)
        proc_dist = ProceduralMemoryEmbedding.embedding.cosine_distance(q_vec)
        proc_stmt = (
            select(ProceduralMemory, proc_dist.label("distance"))
            .join(ProceduralMemoryEmbedding, ProceduralMemoryEmbedding.memory_id == ProceduralMemory.id)
            .where(and_(ProceduralMemory.user_id == user_id, ProceduralMemory.is_active.is_(True)))
            .order_by(proc_dist.asc())
            .limit(top_k)
        )

        procedural_out: List[Dict[str, Any]] = []
        try:
            proc_rows = (await self.session.execute(proc_stmt)).all()
            for proc, dist in proc_rows:
                cos_sim = max(0.0, 1.0 - float(dist or 0.0))
                procedural_out.append({
                    "id": proc.id,
                    "procedure_type": proc.procedure_type,
                    "trigger": proc.trigger,
                    "action": proc.action,
                    "success_rate": proc.success_rate,
                    "score": round(cos_sim, 4),
                })
        except Exception as e:
            logger.warning(f"Normalized procedural retrieval failed: {e}")

        return MemoryContext(
            semantic_memories=semantic_out,
            episodic_memories=episodic_out,
            procedural_memories=procedural_out,
        )
