import asyncio
from typing import Any, Dict

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from app.db.session import get_db
from app.core.config import settings
from app.core.logging import logger
from app.rag.models import model_status

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check(session: AsyncSession = Depends(get_db)):
    health_status = {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "environment": settings.ENVIRONMENT,
        "database": "unknown",
        "pgvector_extension": "unknown",
        "providers": {
            "groq": "configured" if settings.GROQ_API_KEY else "unconfigured",
            "gemini": "configured" if (settings.ENABLE_GEMINI and settings.GEMINI_API_KEY) else "disabled_or_unconfigured",
        },
        "models": model_status(),
    }

    # 1. Database connection check
    try:
        res = await session.execute(text("SELECT 1;"))
        if res.scalar() == 1:
            health_status["database"] = "connected"
    except Exception as e:
        logger.error(f"Health check: database unreachable: {e!r}")
        health_status["database"] = "disconnected"
        health_status["status"] = "degraded"

    # 2. pgvector check
    try:
        vec_res = await session.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector';")
        )
        row = vec_res.scalar_one_or_none()
        health_status["pgvector_extension"] = "installed" if row else "missing"
    except Exception:
        health_status["pgvector_extension"] = "not_available"

    return health_status


@router.get("/live")
async def liveness():
    """Liveness: the process is up and serving. Checks nothing else (a dependency outage must
    not get healthy processes restarted)."""
    return {"status": "alive"}


async def check_database() -> None:
    from app.db.session import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        await session.execute(text("SELECT 1"))


async def check_redis() -> None:
    import redis.asyncio as redis

    client = redis.from_url(settings.REDIS_URL, socket_timeout=2, socket_connect_timeout=2)
    try:
        await client.ping()
    finally:
        await client.aclose()


async def check_checkpointer(runtime: Any) -> None:
    """The graph checkpointer must be reachable (Postgres saver: borrow a pooled connection)."""
    pool = getattr(runtime.checkpointer, "conn", None)
    if pool is None or not hasattr(pool, "connection"):
        return  # in-memory saver (development)
    async with pool.connection() as conn:
        await conn.execute("SELECT 1")


@router.get("/ready")
async def readiness(request: Request):
    """Readiness: 200 only when this instance can serve chat. Database, Redis, the embedding
    and reranker models, the graph runtime and its checkpointer are each checked; any failure
    returns 503 with per-check detail, so the load balancer stops routing here."""
    checks: Dict[str, str] = {}

    async def run(name: str, coro: Any) -> None:
        try:
            await asyncio.wait_for(coro, timeout=3.0)
            checks[name] = "ok"
        except Exception as e:
            checks[name] = f"error: {type(e).__name__}"

    await run("database", check_database())
    await run("redis", check_redis())
    checks["models"] = "ok" if model_status().get("ready") else "not ready"
    runtime = getattr(request.app.state, "graph_runtime", None)
    checks["graph_runtime"] = "ok" if runtime is not None else "not ready"
    if runtime is not None:
        await run("checkpointer", check_checkpointer(runtime))
    ready = all(v == "ok" for v in checks.values())
    return JSONResponse({"ready": ready, "checks": checks}, status_code=200 if ready else 503)


@router.get("/metrics", include_in_schema=False)
async def metrics():
    """Prometheus metrics (aggregated across gunicorn workers when PROMETHEUS_MULTIPROC_DIR is set)."""
    from fastapi.responses import Response

    from app.core.telemetry import metrics_response

    body, content_type = metrics_response()
    return Response(content=body, media_type=content_type)
