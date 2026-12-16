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


@router.get("/ready")
async def readiness(request: Request):
    """Readiness probe: 200 only once the models are loaded and the graph runtime is built.
    Load balancers should route traffic only to ready instances."""
    models = model_status()
    runtime_ready = getattr(request.app.state, "graph_runtime", None) is not None
    ready = bool(models["ready"]) and runtime_ready
    body = {"ready": ready, "models": models, "graph_runtime": runtime_ready}
    return JSONResponse(body, status_code=200 if ready else 503)
