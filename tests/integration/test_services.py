"""Integration checks against real Postgres+pgvector and Redis.

Run with `pytest -m integration --integration` once `make dev-services`
and `alembic upgrade head` have been run. CI runs these against service containers.
"""
import os

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import settings

pytestmark = pytest.mark.integration

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@pytest.fixture
async def engine():
    eng = create_async_engine(settings.DATABASE_URL)
    yield eng
    await eng.dispose()


async def test_postgres_has_pgvector_extension(engine):
    async with engine.connect() as conn:
        version = await conn.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
    assert version is not None, "pgvector extension is not installed"


async def test_database_is_migrated_to_alembic_head(engine):
    script = ScriptDirectory.from_config(Config(os.path.join(REPO_ROOT, "alembic.ini")))
    expected_heads = set(script.get_heads())
    async with engine.connect() as conn:
        rows = await conn.execute(text("SELECT version_num FROM alembic_version"))
        current = {r[0] for r in rows}
    assert current == expected_heads


async def test_vector_similarity_query_runs(engine):
    async with engine.connect() as conn:
        distance = await conn.scalar(text("SELECT '[1,0,0]'::vector <=> '[0,1,0]'::vector"))
    assert distance == pytest.approx(1.0)


async def test_redis_round_trip():
    import redis.asyncio as redis

    client = redis.from_url(os.environ.get("REDIS_URL", settings.CELERY_BROKER_URL))
    try:
        assert await client.ping() is True
        await client.set("integration:ping", "pong", ex=30)
        assert await client.get("integration:ping") == b"pong"
    finally:
        await client.aclose()


def _redis_url() -> str:
    return os.environ.get("REDIS_URL", settings.REDIS_URL)


async def test_redis_counter_store_against_real_redis():
    """The rate limiter's store: atomic increments, TTL set once, delete."""
    import uuid

    from app.core.rate_limit import RedisCounterStore

    store = RedisCounterStore(_redis_url())
    key = f"integration:counter:{uuid.uuid4().hex}"
    try:
        assert await store.incr(key, 1, 60) == 1
        assert await store.incr(key, 4, 600) == 5
        assert 0 < await store.ttl(key) <= 60  # expire(nx=True): the first window sticks
        await store.delete(key)
        assert await store.get(key) == 0
    finally:
        await store._redis.aclose()


async def test_redis_rejects_unauthenticated_clients_when_password_configured():
    from urllib.parse import urlsplit, urlunsplit

    import redis.asyncio as redis
    from redis.exceptions import AuthenticationError, ResponseError

    parts = urlsplit(_redis_url())
    if not parts.password:
        pytest.skip("REDIS_URL has no password (CI service containers cannot set one)")
    anonymous = redis.from_url(urlunsplit(parts._replace(netloc=f"{parts.hostname}:{parts.port or 6379}")))
    try:
        with pytest.raises((AuthenticationError, ResponseError)):
            await anonymous.ping()
    finally:
        await anonymous.aclose()
