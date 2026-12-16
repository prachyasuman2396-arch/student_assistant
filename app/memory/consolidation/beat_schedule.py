from celery.schedules import crontab

CELERY_BEAT_SCHEDULE = {
    "consolidation-episodic-to-semantic-hourly": {
        "task": "app.workers.tasks.consolidation_job_task",
        "schedule": crontab(minute=0),  # Every hour
        "args": ("episodic_to_semantic",),
    },
    "consolidation-semantic-decay-dedup-daily": {
        "task": "app.workers.tasks.consolidation_job_task",
        "schedule": crontab(hour=2, minute=0),  # Daily 02:00
        "args": ("semantic_decay_dedup",),
    },
    "consolidation-knowledge-state-daily": {
        "task": "app.workers.tasks.consolidation_job_task",
        "schedule": crontab(hour=3, minute=0),  # Daily 03:00
        "args": ("knowledge_state_update",),
    },
    "consolidation-procedural-extraction-weekly": {
        "task": "app.workers.tasks.consolidation_job_task",
        "schedule": crontab(day_of_week=0, hour=4, minute=0),  # Weekly Sunday 04:00
        "args": ("procedural_extraction",),
    },
    "consolidation-archive-forgotten-daily": {
        "task": "app.workers.tasks.consolidation_job_task",
        "schedule": crontab(hour=5, minute=0),  # Daily 05:00
        "args": ("archive_forgotten",),
    },
    "consolidation-flashcard-rollup-daily": {
        "task": "app.workers.tasks.consolidation_job_task",
        "schedule": crontab(hour=6, minute=0),  # Daily 06:00
        "args": ("flashcard_review_consolidation",),
    },
    "consolidation-embed-missing-hourly": {
        "task": "app.workers.tasks.consolidation_job_task",
        "schedule": crontab(minute=30),  # Every hour at :30
        "args": ("embed_missing",),
    },
    "memory-retention-daily": {
        "task": "app.workers.tasks.consolidation_job_task",
        "schedule": crontab(hour=7, minute=0),  # Daily 07:00
        "args": ("retention",),
    },
    # Not memory: ingestion recovery, sent to the ingestion queue (see celery_app.task_routes).
    "documents-reconcile-stuck": {
        "task": "app.workers.tasks.reconcile_stuck_documents",
        "schedule": crontab(minute="*/10"),
    },
}
