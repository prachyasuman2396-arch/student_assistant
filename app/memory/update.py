import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.db.models.memory.episodic import EpisodicEvent, EpisodicEventEmbedding
from app.db.models.memory.procedural import ProceduralMemoryInvocation
from app.db.models.memory.semantic import SemanticMemory, SemanticMemoryEmbedding, SemanticMemorySource
from app.documents.embedder import BgeM3Embedder


class NormalizedMemoryUpdater:
    """
    Lightweight end-of-turn Memory Update handler:
      - Always appends a raw episodic_event (no inline consolidation)
      - Optionally inserts a low-confidence candidate semantic_memory for explicit preferences
      - Logs procedural_memory_invocation when an active procedure matched the turn
    """

    def __init__(self, session: AsyncSession, embedder: Optional[BgeM3Embedder] = None):
        self.session = session
        self.embedder = embedder or BgeM3Embedder()

    @traceable(name="memory:normalized_update", run_type="chain")
    async def record_turn(
        self,
        user_id: str,
        query: str,
        final_answer: str,
        conversation_id: Optional[str] = None,
        study_artifacts: Optional[List[Dict[str, Any]]] = None,
        matched_procedure_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not user_id or not query:
            return {"episodic_event_id": None, "candidate_semantic_ids": [], "invocation_ids": []}

        # 1. Write raw episodic event
        ev_type = "study_session"
        if study_artifacts:
            ev_type = "quiz_completed"

        payload = {
            "query": query[:500],
            "answer_preview": final_answer[:300],
            "artifact_count": len(study_artifacts or []),
        }
        ev = EpisodicEvent(
            id=str(uuid.uuid4()),
            user_id=user_id,
            event_type=ev_type,
            payload=payload,
            conversation_id=conversation_id,
        )
        self.session.add(ev)
        await self.session.flush()

        ev_vec, _ = self.embedder.encode_query(f"{ev_type}: {query[:200]}")
        self.session.add(EpisodicEventEmbedding(event_id=ev.id, embedding=ev_vec))

        # 2. Lightweight explicit preference extraction (low confidence; hourly job consolidates)
        cand_ids: List[str] = []
        low_q = query.lower()
        explicit_triggers = ("i prefer", "my goal is", "remember this", "explain concisely", "my preferred")
        if any(t in low_q for t in explicit_triggers):
            summary = query.strip()[:280]
            mem = SemanticMemory(
                id=str(uuid.uuid4()),
                user_id=user_id,
                memory_type="goal" if "goal" in low_q else "preference",
                content=query.strip(),
                content_summary=summary,
                confidence=0.45,  # Low initial confidence until hourly consolidation confirms
                is_active=True,
                recall_count=0,
            )
            self.session.add(mem)
            await self.session.flush()
            m_vec, _ = self.embedder.encode_query(summary)
            self.session.add(
                SemanticMemoryEmbedding(
                    memory_id=mem.id,
                    embedding=m_vec,
                    embedding_model=settings.EMBED_MODEL,
                )
            )
            self.session.add(
                SemanticMemorySource(
                    memory_id=mem.id,
                    source_type="explicit",
                    source_id=ev.id,
                )
            )
            cand_ids.append(mem.id)

        # 3. Log procedural invocations if any active procedures were applied
        inv_ids: List[str] = []
        for pid in matched_procedure_ids or []:
            inv = ProceduralMemoryInvocation(
                id=str(uuid.uuid4()),
                memory_id=pid,
                user_id=user_id,
                context_snapshot={"query": query[:200], "conversation_id": conversation_id},
                outcome="neutral",
                outcome_meta={},
            )
            self.session.add(inv)
            inv_ids.append(inv.id)

        await self.session.commit()
        return {
            "episodic_event_id": ev.id,
            "candidate_semantic_ids": cand_ids,
            "invocation_ids": inv_ids,
        }
