from contextlib import asynccontextmanager
from typing import AsyncGenerator, AsyncIterator
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy import text
from sqlalchemy.pool import NullPool
from app.core.config import settings
from app.core.logging import logger

# Create async engine
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    future=True,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_vector_extension():
    """Ensure the pgvector extension exists in PostgreSQL."""
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            logger.info("pgvector extension verified or initialized.")
    except Exception as e:
        logger.warning(f"Could not initialize pgvector extension directly (may already exist or not on Postgres): {e}")


@asynccontextmanager
async def task_sessionmaker() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Sessions for one Celery task. Tasks run their coroutine with asyncio.run (a new event
    loop each time); asyncpg connections belong to the loop that opened them, so the shared
    pooled engine cannot be reused across tasks. This engine has no pool and is disposed
    when the task ends."""
    task_engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    try:
        yield async_sessionmaker(bind=task_engine, class_=AsyncSession, expire_on_commit=False)
    finally:
        await task_engine.dispose()
