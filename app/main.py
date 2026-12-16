import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.logging import logger
from app.core.request_context import RequestIdMiddleware
from app.core.observability import configure_observability
from app.core.telemetry import setup_tracing
from app.api.v1 import api_v1_router, health_router
from app.graph.runtime import graph_runtime
from app.llm.catalog import check_models_at_startup
from app.rag.models import warm_up_models


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup actions
    logger.info(f"Starting {settings.APP_NAME} in {settings.ENVIRONMENT} mode...")
    configure_observability()
    setup_tracing()
    os.makedirs(settings.UPLOAD_STORAGE_DIR, exist_ok=True)
    # The schema (pgvector extension included) is managed by Alembic: the one-shot `migrate`
    # compose service runs before the API starts. Nothing here changes the schema.
    # Embedding and reranker models load once per process (raises in production on failure).
    await warm_up_models()
    # Configured LLM model IDs must exist at the providers (production: refuse to start).
    await check_models_at_startup()
    # Router, workers, graph and the pooled checkpointer are built once per process.
    async with graph_runtime() as runtime:
        app.state.graph_runtime = runtime
        yield
        app.state.graph_runtime = None
    # Shutdown actions
    logger.info(f"Shutting down {settings.APP_NAME}...")


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "Production-oriented AI study and research assistant "
        "designed for students. Integrates LangGraph, dual-LLM "
        "routing (Groq + Gemini), pgvector document RAG, scholarly literature research, "
        "and active-recall study tools."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS: explicit origins only (Settings rejects "*"), credentials for the refresh cookie.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.CORS_ORIGINS),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    expose_headers=["X-Request-ID", "Retry-After"],
)

# Unhandled exceptions are logged and turned into a request-ID-only 500 by
# RequestIdMiddleware (app/core/request_context.py).

# Outermost, so every response (including errors and streams) carries X-Request-ID.
app.add_middleware(RequestIdMiddleware)

# Register API Routers
app.include_router(health_router)
app.include_router(api_v1_router)


@app.get("/")
async def root():
    return {
        "message": f"Welcome to the {settings.APP_NAME} API",
        "docs": "/docs",
        "health": "/health",
        "version": "0.1.0",
    }
