"""Phase 6.1: Celery workers run one event loop per process and a database engine per process."""
import asyncio
import os

from app.workers import runtime


def test_tasks_in_one_process_share_one_event_loop():
    async def current():
        return asyncio.get_running_loop()

    first = runtime.run(current())
    second = runtime.run(current())
    assert first is second and not first.is_closed()


def test_worker_process_init_creates_the_loop_and_shutdown_closes_it():
    runtime.on_worker_process_init()
    loop = runtime.worker_loop()
    runtime.on_worker_process_shutdown()
    assert loop.is_closed()
    assert runtime.worker_loop() is not loop  # a fresh one on next use


def test_engine_is_per_process(monkeypatch):
    first = runtime.worker_sessionmaker()
    assert runtime.worker_sessionmaker() is first
    monkeypatch.setattr(os, "getpid", lambda: -1)  # as after a fork
    assert runtime.worker_sessionmaker() is not first
