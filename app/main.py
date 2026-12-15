import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.logging import logger
from app.core.request_context import RequestIdMiddleware
from app.core.observability import configure_observability
from app.api.v1 import api_v1_router, health_router
from app.db.session import init_vector_extension


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup actions
    logger.info(f"Starting {settings.APP_NAME} in {settings.ENVIRONMENT} mode...")
    configure_observability()
    os.makedirs(settings.UPLOAD_STORAGE_DIR, exist_ok=True)
    await init_vector_extension()
    yield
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

# CORS Middleware
origins = (
    [o.strip() for o in settings.CORS_ORIGINS]
    if isinstance(settings.CORS_ORIGINS, list)
    else ["*"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if origins else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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
