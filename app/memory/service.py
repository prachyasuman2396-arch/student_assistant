"""Memory service: one memory model (the normalized 4-tier schema).

- Working memory: the trimmed conversation window (trim_messages).
- Semantic memory: durable facts about the student (semantic_memories + vector).
- Episodic memory: what happened in each turn, quiz attempts, reviews (episodic_events + vector).
- Procedural memory: learned "when X, do Y" rules (procedural_memories), built by consolidation.

Reads use NormalizedMemoryRetriever (pgvector cosine). Every write goes through
NormalizedMemoryUpdater. Durable facts are proposed by a small classifier call, gated on the
student saying something about themselves, or added explicitly ("remember this").
The legacy long_term_memories / episodic_memories tables are no longer read or written.
"""
import json
import re
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import logger
from app.db.repositories.profile_repo import ProfileRepository
from app.llm.router import LLMRouter
from app.llm.schemas import ComplexityLevel, LLMMessage, TaskType
from app.memory.validation import InvalidMemoryError, check_memory_text
from app.prompts.fencing import fence, with_trust_policy

SEMANTIC_TYPES = ("goal", "preference", "learning_style", "profile_fact")
# Only a message where the student talks about themselves can hold a durable fact about them.
_FIRST_PERSON = re.compile(r"\b(i|i'm|im|i've|i'd|i'll|my|me|mine|myself)\b", re.IGNORECASE)

MEMORY_CLASSIFIER_PROMPT = """Decide whether the student's message states a DURABLE fact about the
student that should be remembered across sessions: a study goal or deadline, a preference for
how explanations are given, a learning style, or a stable fact about their studies (course,
year, upcoming exam). Questions about dental topics, one-off requests and anything about other
people are NOT durable facts.

Return JSON only: {"store": true|false, "memory_type": "goal"|"preference"|"learning_style"|"profile_fact",
"summary": "<one third-person sentence, at most 200 characters>"}. If store is false, omit the rest."""


class MemoryService:
    def __init__(
        self,
        router: Optional[LLMRouter] = None,
        session_factory: Optional[Callable[[], AsyncSession]] = None,
        embedder: Any = None,
    ):
        self.router = router or LLMRouter()
        self.session_factory = session_factory
        self._embedder = embedder

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from app.rag.models import get_embedder

            self._embedder = get_embedder()
        return self._embedder

    # ------------------------------------------------------------------ working memory
    @staticmethod
    def trim_messages(messages: List[Dict[str, Any]], max_messages: int = 10) -> List[Dict[str, Any]]:
        """Sliding window of recent turns (older turns are summarized by app.graph.history)."""
        return list(messages[-max_messages:]) if messages else []

    # ------------------------------------------------------------------ reads
    async def retrieve_memories_for_query(self, user_id: str, query: str) -> Dict[str, Any]:
        empty: Dict[str, Any] = {"profile": None, "semantic_memories": [], "episodic_memories": [],
                                 "procedural_memories": [], "documents": []}
        if not user_id or self.session_factory is None:
            return empty
        from app.memory.retrieval import NormalizedMemoryRetriever

        session = self.session_factory()
        try:
            profile = None
            p_obj = await ProfileRepository(session).get_by_user_id(user_id)
            if p_obj:
                profile = {
                    "preferred_name": p_obj.preferred_name,
                    "academic_discipline": p_obj.academic_discipline,
                    "current_level": p_obj.current_level,
                    "explanation_style": p_obj.explanation_style,
                    "learning_goals": p_obj.learning_goals or [],
                }
            ctx = await NormalizedMemoryRetriever(session, embedder=self.embedder).retrieve(user_id=user_id, query=query)
            # Which documents the student has (so the planner knows retrieval is possible).
            from sqlalchemy import select

            from app.db.models.document import Document

            documents = list((await session.execute(
                select(Document.filename).where(Document.user_id == user_id, Document.status == "ready")
                .order_by(Document.created_at.desc()).limit(50)
            )).scalars().all())
            await session.commit()  # recall_count / last_recalled_at updates
        except Exception as e:
            # Memory personalizes answers but is not needed to answer: degrade, visibly.
            logger.error(f"Memory retrieval failed for user {user_id}: {e!r}")
            return empty
        finally:
            await session.close()
        return {
            "profile": profile,
            "semantic_memories": ctx.semantic_memories,
            "episodic_memories": ctx.episodic_memories,
            "procedural_memories": ctx.procedural_memories,
            "documents": documents,
        }

    # ------------------------------------------------------------------ classification
    async def classify_durable_memory(self, message: str) -> Optional[Dict[str, str]]:
        """A durable fact the student stated about themselves, or None. Questions and
        messages without a first-person statement never reach the LLM."""
        if not message or not _FIRST_PERSON.search(message):
            return None
        try:
            res = await self.router.execute_with_fallback(
                task_type=TaskType.CLASSIFICATION,
                messages=[
                    LLMMessage(role="system", content=with_trust_policy(MEMORY_CLASSIFIER_PROMPT)),
                    LLMMessage(role="user", content="Student message:\n" + fence("student_message", message, max_chars=1500)),
                ],
                complexity=ComplexityLevel.LOW,
                temperature=0.0,
                max_tokens=120,
                json_schema={"type": "object"},
            )
            data = json.loads(re.sub(r"^```json\s*|\s*```$", "", res.content.strip()))
        except Exception as e:
            logger.warning(f"Memory classifier failed: {e!r}")
            return None
        if not isinstance(data, dict) or data.get("store") is not True:
            return None
        memory_type = data.get("memory_type")
        if memory_type not in SEMANTIC_TYPES:
            return None
        try:
            summary = check_memory_text(str(data.get("summary") or ""), 200)
        except InvalidMemoryError as e:
            logger.warning(f"Memory classifier output rejected: {e}")
            return None
        return {"memory_type": memory_type, "summary": summary}

    # ------------------------------------------------------------------ writes
    async def extract_and_update_memories(
        self,
        user_id: str,
        query: str,
        final_answer: str,
        study_artifacts: Optional[List[Dict[str, Any]]] = None,
        session_id: Optional[str] = None,
        extra_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """End-of-turn update (runs after the response): one episodic event for the turn,
        plus a candidate semantic memory when the classifier finds a durable fact."""
        if not user_id or not query or self.session_factory is None:
            return {"semantic": [], "episodic": []}
        from app.memory.update import NormalizedMemoryUpdater

        candidate = await self.classify_durable_memory(query)
        session = self.session_factory()
        try:
            out = await NormalizedMemoryUpdater(session, embedder=self.embedder).record_turn(
                user_id=user_id,
                query=query,
                final_answer=final_answer,
                conversation_id=session_id,
                study_artifacts=study_artifacts,
                semantic_candidate=candidate,
                extra_events=extra_events,
            )
        finally:
            await session.close()
        return {
            "semantic": [{"id": i, **(candidate or {})} for i in out["candidate_semantic_ids"]],
            "episodic": [{"id": i} for i in out["episodic_event_ids"]],
        }

    async def remember(self, user_id: str, content: str, memory_type: str = "preference") -> str:
        """Explicit "remember this" from the student: stored with high confidence."""
        from app.memory.update import NormalizedMemoryUpdater

        if self.session_factory is None:
            raise RuntimeError("MemoryService has no session factory.")
        session = self.session_factory()
        try:
            return await NormalizedMemoryUpdater(session, embedder=self.embedder).add_semantic_memory(
                user_id=user_id, content=content, memory_type=memory_type, confidence=0.9, source_type="explicit"
            )
        finally:
            await session.close()
