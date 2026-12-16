"""Document ingestion lifecycle: retries, recovery of stuck documents, dead letters (Phase 6.2).

Statuses: queued -> processing -> ready | failed. A failed ingestion is retried by the task
with backoff (the document shows "queued" between attempts); when retries run out the
dead-letter handler marks it failed. Documents stuck in queued/processing longer than
DOC_STUCK_TTL_MINUTES (a lost message, a killed worker) are re-queued by the reconciler, up to
DOC_MAX_RECOVERY_ATTEMPTS times. Students can retry failed or stuck documents themselves.
"""
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import logger
from app.db.models.document import Document

IN_FLIGHT = ("queued", "processing")


class DocumentNotFoundError(LookupError):
    """The document no longer exists (deleted): a permanent error, never retried."""


def _as_utc(value: Optional[datetime]) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def is_stuck(doc: Document, now: Optional[datetime] = None) -> bool:
    ref = now or datetime.now(timezone.utc)
    return doc.status in IN_FLIGHT and _as_utc(doc.updated_at) < ref - timedelta(minutes=settings.DOC_STUCK_TTL_MINUTES)


def can_retry(doc: Document, now: Optional[datetime] = None) -> bool:
    return doc.status == "failed" or is_stuck(doc, now)


def enqueue(document_id: str, user_id: str) -> None:
    """Send the ingestion task. If the broker is down the document stays queued and the
    reconciler picks it up later."""
    if not settings.USE_ASYNC_INGESTION:
        return
    try:
        from app.workers.tasks import ingest_document_task

        ingest_document_task.delay(document_id, user_id)
    except Exception as e:
        logger.warning(f"Could not enqueue ingestion for doc={document_id} ({e!r}); the reconciler will retry.")


async def requeue(session: AsyncSession, doc: Document, reason: str, reset_attempts: bool = False,
                  send: Callable[[str, str], None] = enqueue) -> Document:
    doc.status = "queued"
    doc.error_message = None
    doc.last_error = {**(doc.last_error or {}), "requeued_because": reason}
    doc.ingestion_attempts = 0 if reset_attempts else (doc.ingestion_attempts or 0) + 1
    doc.updated_at = datetime.now(timezone.utc)
    await session.commit()
    send(doc.id, doc.user_id)
    return doc


async def reconcile_stuck(session: AsyncSession, now: Optional[datetime] = None,
                          send: Callable[[str, str], None] = enqueue) -> Dict[str, List[str]]:
    """Re-queue documents stuck in flight; give up (failed) after DOC_MAX_RECOVERY_ATTEMPTS."""
    ref = now or datetime.now(timezone.utc)
    cutoff = ref - timedelta(minutes=settings.DOC_STUCK_TTL_MINUTES)
    stuck = list((await session.execute(
        select(Document).where(and_(Document.status.in_(IN_FLIGHT), Document.updated_at < cutoff))
        .with_for_update(skip_locked=True)
    )).scalars().all())
    requeued, failed = [], []
    for doc in stuck:
        if (doc.ingestion_attempts or 0) >= settings.DOC_MAX_RECOVERY_ATTEMPTS:
            doc.status = "failed"
            doc.error_message = "Processing did not finish. Please try uploading the document again."
            doc.last_error = {"stage": "reconciler", "error": "stuck", "attempts": doc.ingestion_attempts}
            failed.append(doc.id)
        else:
            doc.status = "queued"
            doc.ingestion_attempts = (doc.ingestion_attempts or 0) + 1
            doc.updated_at = ref
            requeued.append(doc.id)
    await session.commit()
    by_id = {d.id: d for d in stuck}
    for doc_id in requeued:
        send(doc_id, by_id[doc_id].user_id)
    if stuck:
        logger.warning(f"Reconciler: requeued {len(requeued)} stuck documents, failed {len(failed)}.")
    return {"requeued": requeued, "failed": failed}


async def mark_dead_lettered(session: AsyncSession, document_id: str, error: Dict[str, Any], attempts: int) -> bool:
    doc = await session.get(Document, document_id)
    if doc is None:
        return False
    doc.status = "failed"
    doc.error_message = "We couldn't process this document. You can retry it."
    doc.last_error = {**error, "dead_lettered": True, "attempts": attempts}
    await session.commit()
    return True
