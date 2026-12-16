"""Runs a consolidation job for every user with memory, once at a time (Phase 5.4).

- A Redis lock per job type: a second beat, a manual trigger or an overrunning previous run
  is skipped instead of processing the same events twice.
- Users run one by one, each in its own session and transaction, so one user's bad data does
  not roll back or stop everyone else. Each job keeps a per-user watermark (its last
  successful ConsolidationJob), so re-runs only see new data.
"""
import inspect
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import select, union
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.locks import RedisLock
from app.core.logging import logger
from app.db.models.memory.episodic import EpisodicEvent
from app.db.models.memory.procedural import ProceduralMemory
from app.db.models.memory.semantic import SemanticMemory
from app.db.models.study import FlashcardReview
from app.memory.consolidation import jobs

JOBS: Dict[str, Callable[..., Any]] = {
    "episodic_to_semantic": jobs.run_episodic_to_semantic,
    "semantic_decay_dedup": jobs.run_semantic_decay_and_dedup,
    "knowledge_state_update": jobs.run_knowledge_state_update,
    "procedural_extraction": jobs.run_procedural_extraction,
    "archive_forgotten": jobs.run_archive_forgotten,
    "flashcard_review_consolidation": jobs.run_flashcard_review_consolidation,
    "embed_missing": jobs.run_embed_missing,
    "retention": jobs.run_retention,
}


async def _users_with_memory(session: AsyncSession) -> List[str]:
    q = union(
        select(EpisodicEvent.user_id),
        select(SemanticMemory.user_id),
        select(ProceduralMemory.user_id),
        select(FlashcardReview.user_id),
    )
    return sorted(str(r[0]) for r in (await session.execute(q)).all())


async def run_consolidation(
    job_type: str,
    redis: Any,
    session_factory: Callable[[], AsyncSession],
    user_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    fn = JOBS[job_type]
    lock = RedisLock(redis, f"consolidation:{job_type}", ttl_seconds=settings.CONSOLIDATION_LOCK_TTL_SECONDS)
    if not await lock.acquire():
        logger.info(f"Consolidation {job_type} already running; skipped.")
        return {"status": "skipped_locked", "job_type": job_type}
    try:
        if user_id:
            user_ids = [user_id]
        else:
            listing = session_factory()
            try:
                user_ids = await _users_with_memory(listing)
            finally:
                await listing.close()

        kwargs = {"now": now} if now is not None and "now" in inspect.signature(fn).parameters else {}
        failed: List[str] = []
        for uid in user_ids:
            session = session_factory()
            try:
                await fn(session=session, user_id=uid, **kwargs)
            except Exception as e:  # the job records its own failure row; keep going
                logger.error(f"Consolidation {job_type} failed for user {uid}: {e!r}")
                failed.append(uid)
            finally:
                await session.close()
        return {"status": "done", "job_type": job_type, "users": len(user_ids),
                "succeeded": len(user_ids) - len(failed), "failed": failed}
    finally:
        await lock.release()
