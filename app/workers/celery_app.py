from celery import Celery
from kombu import Exchange, Queue
from app.core.config import settings
from app.memory.consolidation.beat_schedule import CELERY_BEAT_SCHEDULE

celery_app = Celery(
    "student_assistant_workers",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

default_exchange = Exchange("ingestion", type="direct")
dlq_exchange = Exchange("ingestion_dlq", type="direct")
consolidation_exchange = Exchange("consolidation", type="direct")

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_queues=(
        Queue("ingestion", exchange=default_exchange, routing_key="ingestion"),
        Queue("dlq", exchange=dlq_exchange, routing_key="dlq"),
        # Memory consolidation has its own worker so long jobs never delay document ingestion.
        Queue("consolidation", exchange=consolidation_exchange, routing_key="consolidation"),
    ),
    task_default_queue="ingestion",
    task_default_exchange="ingestion",
    task_default_routing_key="ingestion",
    task_routes={
        "app.workers.tasks.ingest_document_task": {"queue": "ingestion"},
        "app.workers.tasks.dead_letter_handler": {"queue": "dlq"},
        "app.workers.tasks.consolidation_job_task": {"queue": "consolidation"},
        "app.workers.tasks.reconcile_stuck_documents": {"queue": "ingestion"},
    },
    beat_schedule=CELERY_BEAT_SCHEDULE,
)

# Registers the per-process event loop and engine (worker_process_init/shutdown signals).
import app.workers.runtime  # noqa: E402,F401
