"""The single write path for memory (normalized schema). Every memory write in the app goes
through NormalizedMemoryUpdater: chat turns, explicit "remember this", quiz attempts,
flashcard reviews. Consolidation jobs then promote, merge, decay and archive."""
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.observability import traceable
from app.db.models.memory.episodic import EpisodicEvent, EpisodicEventEmbedding
from app.db.models.memory.procedural import ProceduralMemoryInvocation
from app.db.models.memory.semantic import SemanticMemory, SemanticMemoryEmbedding, SemanticMemorySource
from app.memory.validation import check_memory_text
from app.rag.models import get_embedder

EVENT_TYPES = (
    "study_session", "quiz_completed", "flashcard_review", "web_research",
    "struggle_detected", "concept_mastered", "topic_explored", "pdf_uploaded",
)
CLASSIFIER_CONFIDENCE = 0.6  # consolidation raises or decays it
EXPLICIT_CONFIDENCE = 0.9


class NormalizedMemoryUpdater:
    def __init__(self, session: AsyncSession, embedder: Any = None):
        self.session = session
        self.embedder = embedder or get_embedder()

    async def _event(
        self,
        user_id: str,
        event_type: str,
        payload: Dict[str, Any],
        embed_text: str,
        conversation_id: Optional[str] = None,
        quiz_attempt_id: Optional[str] = None,
    ) -> str:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Unknown episodic event type {event_type!r}")
        ev = EpisodicEvent(
            id=str(uuid.uuid4()), user_id=user_id, event_type=event_type, payload=payload,
            conversation_id=conversation_id, quiz_attempt_id=quiz_attempt_id,
        )
        self.session.add(ev)
        await self.session.flush()
        vec = await self.embedder.aembed_query(embed_text[:500])
        self.session.add(EpisodicEventEmbedding(event_id=ev.id, embedding=vec))
        return ev.id

    async def _semantic(self, user_id: str, content: str, memory_type: str, confidence: float,
                        source_type: str, source_id: str) -> str:
        content = check_memory_text(content)
        summary = content[:280]
        mem = SemanticMemory(
            id=str(uuid.uuid4()), user_id=user_id, memory_type=memory_type, content=content,
            content_summary=summary, confidence=confidence, is_active=True, recall_count=0,
        )
        self.session.add(mem)
        await self.session.flush()
        vec = await self.embedder.aembed_query(summary)
        self.session.add(SemanticMemoryEmbedding(memory_id=mem.id, embedding=vec, embedding_model=self.embedder.model_id))
        self.session.add(SemanticMemorySource(memory_id=mem.id, source_type=source_type, source_id=source_id))
        return mem.id

    @traceable(name="memory:normalized_update", run_type="chain")
    async def record_turn(
        self,
        user_id: str,
        query: str,
        final_answer: str,
        conversation_id: Optional[str] = None,
        study_artifacts: Optional[List[Dict[str, Any]]] = None,
        matched_procedure_ids: Optional[List[str]] = None,
        semantic_candidate: Optional[Dict[str, str]] = None,
        extra_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """One chat turn. Generated practice items are a study session, not a completed quiz:
        "quiz_completed" is only written when the student answers (record_quiz_attempt)."""
        if not user_id or not query:
            return {"episodic_event_ids": [], "candidate_semantic_ids": [], "invocation_ids": []}

        turn_id = await self._event(
            user_id, "study_session",
            {"query": query[:500], "answer_preview": final_answer[:300],
             "artifact_count": len(study_artifacts or [])},
            embed_text=query, conversation_id=conversation_id,
        )
        event_ids = [turn_id]
        for extra in extra_events or []:
            event_ids.append(await self._event(
                user_id, extra["event_type"], extra.get("payload", {}),
                embed_text=extra.get("embed_text") or query, conversation_id=conversation_id,
            ))

        cand_ids: List[str] = []
        if semantic_candidate:
            cand_ids.append(await self._semantic(
                user_id, semantic_candidate["summary"], semantic_candidate["memory_type"],
                CLASSIFIER_CONFIDENCE, source_type="classifier", source_id=turn_id,
            ))

        inv_ids: List[str] = []
        for pid in matched_procedure_ids or []:
            inv = ProceduralMemoryInvocation(
                id=str(uuid.uuid4()), memory_id=pid, user_id=user_id,
                context_snapshot={"query": query[:200], "conversation_id": conversation_id},
                outcome="neutral", outcome_meta={},
            )
            self.session.add(inv)
            inv_ids.append(inv.id)

        await self.session.commit()
        return {"episodic_event_ids": event_ids, "candidate_semantic_ids": cand_ids, "invocation_ids": inv_ids}

    async def add_semantic_memory(self, user_id: str, content: str, memory_type: str = "preference",
                                  confidence: float = EXPLICIT_CONFIDENCE, source_type: str = "explicit") -> str:
        mem_id = await self._semantic(user_id, content, memory_type, confidence, source_type, source_id=user_id)
        await self.session.commit()
        return mem_id

    async def record_event(self, user_id: str, event_type: str, payload: Dict[str, Any], embed_text: str,
                           quiz_attempt_id: Optional[str] = None, commit: bool = True) -> str:
        ev_id = await self._event(user_id, event_type, payload, embed_text, quiz_attempt_id=quiz_attempt_id)
        if commit:
            await self.session.commit()
        return ev_id
