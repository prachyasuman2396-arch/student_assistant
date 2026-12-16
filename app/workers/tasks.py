from typing import Any, Dict
from app.core.logging import logger
from app.workers.celery_app import celery_app
from app.workers.runtime import run


@celery_app.task(name="app.workers.tasks.dead_letter_handler", queue="dlq")
def dead_letter_handler(doc_id: str, user_id: str, error_payload: Dict[str, Any], attempts: int = 0) -> Dict[str, Any]:
    """Dead-letter sink for ingestion that failed every retry: marks the document failed (the
    student sees it and can retry) and logs it for operators."""
    async def _mark() -> bool:
        from app.documents.lifecycle import mark_dead_lettered
        from app.workers.runtime import worker_sessionmaker

        async with worker_sessionmaker()() as session:
            return await mark_dead_lettered(session, doc_id, error_payload, attempts)

    found = run(_mark())
    logger.error(f"[DLQ] Ingestion permanently failed for doc={doc_id} user={user_id} "
                 f"after {attempts} attempts: {error_payload}")
    return {"doc_id": doc_id, "user_id": user_id, "status": "dead_lettered" if found else "document_gone",
            "error": error_payload}


async def _run_async_ingestion(document_id: str, user_id: str, final_attempt: bool) -> Dict[str, Any]:
    from app.documents.ingestion_service import IngestionService
    from app.workers.runtime import worker_sessionmaker

    async with worker_sessionmaker()() as session:
        service = IngestionService(session)
        doc = await service.run_ingestion_pipeline(document_id=document_id, user_id=user_id,
                                                   final_attempt=final_attempt)
        return {
            "document_id": doc.id,
            "status": doc.status,
            "page_count": doc.page_count,
            "chunk_count": doc.chunk_count,
            "triage_summary": doc.triage_summary,
        }


@celery_app.task(bind=True, name="app.workers.tasks.ingest_document_task", acks_late=True)
def ingest_document_task(self, document_id: str, user_id: str) -> Dict[str, Any]:
    """triage -> extract -> chunk -> embed -> store -> ready. Transient failures retry with
    exponential backoff (INGESTION_MAX_RETRIES); then the dead-letter handler marks the document
    failed. A deleted document is a permanent error: no retry, no dead letter. Re-running is
    safe: chunk storage is idempotent."""
    from app.core.config import settings
    from app.documents.lifecycle import DocumentNotFoundError

    retries = self.request.retries
    final = retries >= settings.INGESTION_MAX_RETRIES
    try:
        return run(_run_async_ingestion(document_id, user_id, final_attempt=final))
    except DocumentNotFoundError:
        logger.info(f"Ingestion skipped: doc={document_id} no longer exists.")
        return {"document_id": document_id, "status": "deleted"}
    except Exception as exc:
        if not final:
            countdown = 5 * (2 ** retries)
            logger.warning(f"Retrying ingestion for doc={document_id} "
                           f"(attempt {retries + 1}/{settings.INGESTION_MAX_RETRIES}) in {countdown}s: {exc!r}")
            raise self.retry(exc=exc, countdown=countdown, max_retries=settings.INGESTION_MAX_RETRIES)
        dead_letter_handler.delay(document_id, user_id,
                                  {"error": str(exc)[:500], "error_type": type(exc).__name__}, retries + 1)
        raise


@celery_app.task(name="app.workers.tasks.reconcile_stuck_documents")
def reconcile_stuck_documents() -> Dict[str, Any]:
    """Beat: re-queue documents stuck in queued/processing (lost messages, killed workers)."""
    async def _go() -> Dict[str, Any]:
        from app.documents.lifecycle import reconcile_stuck
        from app.workers.runtime import worker_sessionmaker

        async with worker_sessionmaker()() as session:
            return await reconcile_stuck(session)

    return run(_go())


@celery_app.task(name="app.workers.tasks.consolidation_job_task")
def consolidation_job_task(job_type: str, user_id: str | None = None, now_iso: str | None = None) -> Dict[str, Any]:
    """Celery Beat entrypoint (queue 'consolidation'): one job type for every user with memory,
    under a Redis lock. ``now_iso`` replays a run as of a past/future time (backfills, tests)."""
    async def _run() -> Dict[str, Any]:
        from datetime import datetime

        import redis.asyncio as redis

        from app.core.config import settings
        from app.memory.consolidation.runner import run_consolidation
        from app.workers.runtime import worker_sessionmaker

        client = redis.from_url(settings.REDIS_URL, socket_timeout=5, socket_connect_timeout=5)
        try:
            return await run_consolidation(
                job_type, redis=client, session_factory=worker_sessionmaker(), user_id=user_id,
                now=datetime.fromisoformat(now_iso) if now_iso else None,
            )
        finally:
            await client.aclose()

    return run(_run())
