"""Process-wide graph runtime: built once in the app lifespan, shared by every request.

- One LLMRouter (so provider health / the circuit breaker is shared), one ResearchService,
  one DentalGraphNodes (workers) and one compiled graph.
- One pooled AsyncPostgresSaver checkpointer (psycopg pool, ``setup()`` once). In
  production startup fails if Postgres cannot be reached; elsewhere it falls back to an
  in-memory saver with a warning.
- Database sessions are per request: graph code asks the factories for a repository, the
  factory opens a fresh AsyncSession inside the current ``db_scope()``, and the scope
  closes every session it opened when the request (or background task) ends. Outside a
  scope the factories raise instead of leaking a session.
"""
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, AsyncIterator, List, Optional

from fastapi import HTTPException, Request
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import logger

_sessions: ContextVar[Optional[List[AsyncSession]]] = ContextVar("graph_db_sessions", default=None)


@asynccontextmanager
async def db_scope() -> AsyncIterator[None]:
    """Sessions opened by graph factories inside this block are closed when it ends."""
    opened: List[AsyncSession] = []
    token = _sessions.set(opened)
    try:
        yield
    finally:
        _sessions.reset(token)
        for s in opened:
            try:
                await s.close()
            except Exception as e:  # closing must not mask the request's own outcome
                logger.warning(f"Could not close graph DB session: {e!r}")


def new_session() -> AsyncSession:
    opened = _sessions.get()
    if opened is None:
        raise RuntimeError("Graph database access outside db_scope(); wrap the request in db_scope().")
    from app.db.session import AsyncSessionLocal

    s = AsyncSessionLocal()
    opened.append(s)
    return s


# ------------------------------------------------------------------------------------------
# Checkpointer
# ------------------------------------------------------------------------------------------
def psycopg_dsn(database_url: str) -> str:
    """SQLAlchemy URL (postgresql+asyncpg://...) -> libpq DSN for psycopg."""
    url = make_url(database_url)
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


@asynccontextmanager
async def open_checkpointer(database_url: str, environment: str) -> AsyncIterator[BaseCheckpointSaver]:
    if not database_url.startswith("postgresql"):
        if environment == "production":
            raise RuntimeError("Production requires a PostgreSQL DATABASE_URL for graph checkpoints.")
        yield MemorySaver()
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(
        conninfo=psycopg_dsn(database_url),
        min_size=1,
        max_size=settings.CHECKPOINT_POOL_SIZE,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    try:
        await pool.open(wait=True, timeout=settings.CHECKPOINT_CONNECT_TIMEOUT_SECONDS)
        saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
        await saver.setup()
    except Exception as e:
        await pool.close()
        if environment == "production":
            raise RuntimeError(f"Could not set up the Postgres graph checkpointer: {e!r}") from e
        logger.warning(f"Postgres checkpointer unavailable ({e!r}); using in-memory checkpoints (development only).")
        yield MemorySaver()
        return
    try:
        logger.info("Graph checkpointer: AsyncPostgresSaver (pooled).")
        yield saver
    finally:
        await pool.close()


# ------------------------------------------------------------------------------------------
# Runtime
# ------------------------------------------------------------------------------------------
@dataclass
class GraphRuntime:
    router: Any
    research_service: Any
    nodes: Any
    graph: Any
    checkpointer: BaseCheckpointSaver


def build_runtime(
    checkpointer: BaseCheckpointSaver, router: Any = None, research_service: Any = None, redis_client: Any = None
) -> GraphRuntime:
    from app.db.repositories.episodic_repo import EpisodicRepository
    from app.db.repositories.memory_repo import MemoryRepository
    from app.db.repositories.profile_repo import ProfileRepository
    from app.graph.nodes import DentalGraphNodes
    from app.graph.workflow import create_study_graph
    from app.llm.router import LLMRouter
    from app.research.web.worker import WebWorker
    from app.rag.retriever import HybridRAGRetriever
    from app.research.service import ResearchService
    from app.study.service import StudyService

    router = router or LLMRouter()
    research_service = research_service or ResearchService()
    nodes = DentalGraphNodes(
        router=router,
        research_service=research_service,
        # Each retrieval leg (dense, full-text) gets its own session so they can run concurrently.
        retriever_factory=lambda: HybridRAGRetriever(session_factory=new_session),
        profile_repo_factory=lambda: ProfileRepository(new_session()),
        memory_repo_factory=lambda: MemoryRepository(new_session()),
        episodic_repo_factory=lambda: EpisodicRepository(new_session()),
        study_service_factory=lambda: StudyService(new_session(), router=router),
        # The web worker caches pages/robots.txt in Redis and stores evidence cards in
        # Postgres; without these it silently did neither (Phase 4.4).
        web_worker=WebWorker(router=router, session_factory=new_session, redis_client=redis_client),
    )
    graph = create_study_graph(nodes, checkpointer=checkpointer)
    return GraphRuntime(router=router, research_service=research_service, nodes=nodes, graph=graph,
                        checkpointer=checkpointer)


@asynccontextmanager
async def graph_runtime() -> AsyncIterator[GraphRuntime]:
    import redis.asyncio as redis

    redis_client = redis.from_url(settings.REDIS_URL, socket_timeout=2, socket_connect_timeout=2)
    try:
        async with open_checkpointer(settings.DATABASE_URL, settings.ENVIRONMENT) as checkpointer:
            yield build_runtime(checkpointer, redis_client=redis_client)
    finally:
        await redis_client.aclose()


def get_runtime(request: Request) -> Optional[GraphRuntime]:
    """FastAPI dependency: the runtime the lifespan built (None before startup finishes).
    Endpoints call ``require_runtime`` after their cheap checks (auth, rate limits)."""
    return getattr(request.app.state, "graph_runtime", None)


def require_runtime(runtime: Optional[GraphRuntime]) -> GraphRuntime:
    if runtime is None:
        logger.error("Graph runtime is not initialized (application lifespan did not run).")
        raise HTTPException(status_code=503, detail="The assistant is starting up. Please try again shortly.")
    return runtime
