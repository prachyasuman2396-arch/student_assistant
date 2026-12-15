"""Phase 2.4: one pooled Postgres checkpointer; production refuses to start without it."""
import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.core.config import settings
from app.graph.runtime import open_checkpointer, psycopg_dsn


def test_asyncpg_url_becomes_a_psycopg_dsn():
    dsn = psycopg_dsn("postgresql+asyncpg://app:s3cr%40t@db:5432/study")
    assert dsn == "postgresql://app:s3cr%40t@db:5432/study"


async def test_development_falls_back_to_memory_when_postgres_is_unreachable(monkeypatch):
    monkeypatch.setattr(settings, "CHECKPOINT_CONNECT_TIMEOUT_SECONDS", 0.2)
    async with open_checkpointer("postgresql+asyncpg://u:p@127.0.0.1:1/db", "development") as saver:
        assert isinstance(saver, MemorySaver)


async def test_production_fails_startup_when_postgres_is_unreachable(monkeypatch):
    monkeypatch.setattr(settings, "CHECKPOINT_CONNECT_TIMEOUT_SECONDS", 0.2)
    with pytest.raises(RuntimeError, match="checkpointer"):
        async with open_checkpointer("postgresql+asyncpg://u:p@127.0.0.1:1/db", "production"):
            pass


async def test_production_requires_postgres():
    with pytest.raises(RuntimeError, match="PostgreSQL"):
        async with open_checkpointer("sqlite+aiosqlite:///x.db", "production"):
            pass
