"""Per-process runtime for Celery workers (Phase 6.1).

Celery tasks are synchronous functions; our work is async. Each worker process gets ONE event
loop (created at worker_process_init, after the fork) and ONE async engine bound to it, so
pooled asyncpg connections are reused across tasks instead of being created per task or, worse,
reused from a loop that no longer exists. Tasks call ``run(coro)``.
"""
import asyncio
import os
from typing import Any, Coroutine, Optional, TypeVar

from celery.signals import worker_process_init, worker_process_shutdown
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings

T = TypeVar("T")

_loop: Optional[asyncio.AbstractEventLoop] = None
_engine: Optional[AsyncEngine] = None
_maker: Optional[async_sessionmaker[AsyncSession]] = None
_engine_pid: Optional[int] = None


def worker_loop() -> asyncio.AbstractEventLoop:
    global _loop
    if _loop is None or _loop.is_closed():
        _loop = asyncio.new_event_loop()
    return _loop


def run(coro: Coroutine[Any, Any, T]) -> T:
    """Run a task's coroutine on this process's event loop."""
    loop = worker_loop()
    asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def worker_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Sessions on this process's engine (re-created after a fork: connections are per process)."""
    global _engine, _maker, _engine_pid
    if _maker is None or _engine_pid != os.getpid():
        _engine = create_async_engine(settings.DATABASE_URL, pool_pre_ping=True,
                                      pool_size=settings.WORKER_DB_POOL_SIZE, max_overflow=0)
        _maker = async_sessionmaker(bind=_engine, class_=AsyncSession, expire_on_commit=False)
        _engine_pid = os.getpid()
    return _maker


@worker_process_init.connect
def on_worker_process_init(**_: Any) -> None:
    global _engine, _maker, _engine_pid
    _engine = _maker = _engine_pid = None  # never reuse a parent process's connections
    worker_loop()


@worker_process_shutdown.connect
def on_worker_process_shutdown(**_: Any) -> None:
    global _loop, _engine, _maker, _engine_pid
    if _loop is not None and not _loop.is_closed():
        if _engine is not None and _engine_pid == os.getpid():
            _loop.run_until_complete(_engine.dispose())
        _loop.close()
    _loop = None
    _engine = _maker = _engine_pid = None
