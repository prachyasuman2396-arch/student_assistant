"""Phase 6.2: ingestion retries with backoff, dead-letters when retries run out, and never
retries a document that no longer exists."""
from unittest.mock import MagicMock, patch

import pytest
from celery.exceptions import Retry

from app.core.config import settings
from app.documents.lifecycle import DocumentNotFoundError
from app.workers import tasks


def _run(retries, error):
    task = tasks.ingest_document_task
    with patch.object(tasks, "_run_async_ingestion", MagicMock(side_effect=lambda *a, **k: _raise(error))), \
         patch.object(tasks, "run", side_effect=lambda coro: coro), \
         patch.object(task, "retry", side_effect=Retry("retry")) as retry, \
         patch.object(tasks.dead_letter_handler, "delay") as dlq:
        task.push_request(retries=retries)
        try:
            outcome = None
            try:
                outcome = task.run("doc-1", "user-1")
            except Retry:
                outcome = "retry"
            except Exception as e:
                outcome = e
        finally:
            task.pop_request()
    return outcome, retry, dlq


def _raise(error):
    raise error


@pytest.mark.parametrize("retries,countdown", [(0, 5), (1, 10), (2, 20)])
def test_transient_failures_retry_with_exponential_backoff(retries, countdown):
    outcome, retry, dlq = _run(retries, RuntimeError("extractor crashed"))
    assert outcome == "retry"
    assert retry.call_args.kwargs["countdown"] == countdown
    dlq.assert_not_called()


def test_last_failure_goes_to_the_dead_letter_queue():
    outcome, retry, dlq = _run(settings.INGESTION_MAX_RETRIES, RuntimeError("extractor crashed"))
    assert isinstance(outcome, RuntimeError)
    retry.assert_not_called()
    doc_id, user_id, payload, attempts = dlq.call_args.args
    assert (doc_id, user_id, payload["error_type"], attempts) == ("doc-1", "user-1", "RuntimeError", 4)


def test_deleted_document_is_not_retried_or_dead_lettered():
    outcome, retry, dlq = _run(0, DocumentNotFoundError("gone"))
    assert outcome == {"document_id": "doc-1", "status": "deleted"}
    retry.assert_not_called()
    dlq.assert_not_called()


def test_reconciler_runs_on_beat_in_the_ingestion_queue():
    from app.memory.consolidation.beat_schedule import CELERY_BEAT_SCHEDULE
    from app.workers.celery_app import celery_app

    assert any(e["task"] == "app.workers.tasks.reconcile_stuck_documents" for e in CELERY_BEAT_SCHEDULE.values())
    assert celery_app.conf.task_routes["app.workers.tasks.reconcile_stuck_documents"] == {"queue": "ingestion"}
