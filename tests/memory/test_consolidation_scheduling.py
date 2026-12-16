"""Phase 5.4: beat runs consolidation on its own queue, once at a time, user by user."""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import yaml

from app.core.locks import RedisLock
from app.memory.consolidation import runner
from app.memory.consolidation.beat_schedule import CELERY_BEAT_SCHEDULE
from app.workers.celery_app import celery_app

ROOT = Path(__file__).resolve().parents[2]


class FakeRedis:
    def __init__(self):
        self.store = {}

    async def set(self, key, value, nx=False, ex=None):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def eval(self, script, numkeys, key, token):
        if self.store.get(key) == token:
            del self.store[key]
            return 1
        return 0


def test_consolidation_runs_on_its_own_queue():
    route = celery_app.conf.task_routes["app.workers.tasks.consolidation_job_task"]
    assert route == {"queue": "consolidation"}
    assert "consolidation" in {q.name for q in celery_app.conf.task_queues}
    jobs = {entry["args"][0] for entry in CELERY_BEAT_SCHEDULE.values()
            if entry["task"] == "app.workers.tasks.consolidation_job_task"}
    assert {"episodic_to_semantic", "semantic_decay_dedup", "archive_forgotten", "embed_missing", "retention"} <= jobs


def test_compose_runs_beat_and_a_consolidation_worker():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    assert "celery -A app.workers.celery_app beat" in services["celery_beat"]["command"]
    assert "-Q consolidation" in services["celery_consolidation"]["command"]
    assert "consolidation" not in services["celery_worker"]["command"]  # ingestion worker stays separate


async def test_lock_admits_one_holder_and_only_the_holder_releases_it():
    redis = FakeRedis()
    a, b = RedisLock(redis, "consolidation:x", ttl_seconds=60), RedisLock(redis, "consolidation:x", ttl_seconds=60)
    assert await a.acquire() is True
    assert await b.acquire() is False
    await b.release()  # not the holder: must not free a's lock
    assert await RedisLock(redis, "consolidation:x", 60).acquire() is False
    await a.release()
    assert await b.acquire() is True


async def test_a_second_run_while_one_is_in_progress_is_skipped():
    redis = FakeRedis()
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_job(session, user_id=None, **kw):
        started.set()
        await release.wait()
        return MagicMock(status="done")

    with patch.dict(runner.JOBS, {"episodic_to_semantic": slow_job}), \
         patch.object(runner, "_users_with_memory", AsyncMock(return_value=["u1"])):
        first = asyncio.create_task(runner.run_consolidation("episodic_to_semantic", redis=redis,
                                                            session_factory=lambda: AsyncMock()))
        await started.wait()
        second = await runner.run_consolidation("episodic_to_semantic", redis=redis, session_factory=lambda: AsyncMock())
        release.set()
        assert second["status"] == "skipped_locked"
        assert (await first)["status"] == "done"


async def test_users_run_in_their_own_sessions_and_one_failure_does_not_stop_the_rest():
    sessions = []

    def factory():
        s = AsyncMock()
        sessions.append(s)
        return s

    async def job(session, user_id=None, **kw):
        if user_id == "u2":
            raise RuntimeError("bad data for u2")
        return MagicMock(status="done")

    with patch.dict(runner.JOBS, {"semantic_decay_dedup": job}), \
         patch.object(runner, "_users_with_memory", AsyncMock(return_value=["u1", "u2", "u3"])):
        out = await runner.run_consolidation("semantic_decay_dedup", redis=FakeRedis(), session_factory=factory)
    assert out == {"status": "done", "job_type": "semantic_decay_dedup", "users": 3, "succeeded": 2, "failed": ["u2"]}
    user_sessions = sessions[1:]  # the first session lists the users
    assert len(user_sessions) == 3 and all(s.close.await_count == 1 for s in user_sessions)
