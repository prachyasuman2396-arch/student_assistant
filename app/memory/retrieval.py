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


STYLE_TYPES = ("preference", "learning_style")


class MemoryContext(BaseModel):
    semantic_memories: List[Dict[str, Any]] = Field(default_factory=list)
    episodic_memories: List[Dict[str, Any]] = Field(default_factory=list)
    procedural_memories: List[Dict[str, Any]] = Field(default_factory=list)


class NormalizedMemoryRetriever:
    """
    Retrieves active semantic and procedural memories for a tenant `user_id`
    using BAAI/bge-m3 cosine similarity (top-k=5 each), boosted by recall_count & recency.
    """

    def __init__(self, session: AsyncSession, embedder: Optional[BgeM3Embedder] = None, reranker: Any = None):
        self.session = session
        self.embedder = embedder or get_embedder()
        self._reranker = reranker

    @property
    def reranker(self) -> Any:
        if self._reranker is None:
            from app.rag.models import get_reranker

            self._reranker = get_reranker()
        return self._reranker

    async def _relevance(self, query: str, texts: List[str], cosines: List[float]) -> List[float]:
        """Cross-encoder relevance (bge-reranker), which separates related from unrelated
        memories where dense cosine does not; the lexical test backend falls back to cosine."""
        if self.reranker.backend != "model":
            return cosines
        from app.rag.models import run_model

        return await run_model(self.reranker.score, query, texts)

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
            .limit(top_k * 4)
        )

        semantic_out: List[Dict[str, Any]] = []
        sem_rows = (await self.session.execute(sem_stmt)).all()
        style = [m for m, _ in sem_rows if m.memory_type in STYLE_TYPES]
        topical = [(m, max(0.0, 1.0 - float(d if d is not None else 1.0)))
                   for m, d in sem_rows if m.memory_type not in STYLE_TYPES]

        # Style memories (how the student likes to learn) apply to every answer. They are not
        # counted as recalled, so they still fade unless the student restates them.
        style.sort(key=lambda m: m.confidence, reverse=True)
        picked: List[tuple] = [(m, None) for m in style[:3]]

        # Topical memories (goals, knowledge state, facts) only when relevant to this query.
        if topical:
            gate = settings.MEMORY_RERANK_MIN_SCORE if self.reranker.backend == "model" else settings.MEMORY_MIN_SIMILARITY
            scores = await self._relevance(query, [m.content_summary for m, _ in topical], [c for _, c in topical])
            relevant = sorted(((s, m) for (m, _), s in zip(topical, scores) if s >= gate),
                              key=lambda x: x[0], reverse=True)[:top_k]
            for score, mem in relevant:
                # Only memories actually used count as recalled (recall protects from decay).
                mem.recall_count += 1
                mem.last_recalled_at = now
                picked.append((mem, score))

        for mem, score in picked:
            semantic_out.append({
                "id": mem.id,
                "memory_type": mem.memory_type,
                "content": mem.content,
                "content_summary": mem.content_summary,
                "confidence": mem.confidence,
                "recall_count": mem.recall_count,
                "score": None if score is None else round(float(score), 4),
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
