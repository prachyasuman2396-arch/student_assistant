"""Process-wide embedding and reranking models.

The models are large (BGE-M3 and bge-reranker-v2-m3 are ~2.3 GB each), so each process
loads them once: ``warm_up_models()`` in the app lifespan (and lazily in Celery workers),
and every caller uses ``get_embedder()`` / ``get_reranker()``. Inference is CPU-bound, so it
runs through ``run_model`` in a thread pool bounded by MODEL_MAX_THREADS, keeping the
event loop free and memory flat under concurrency.
"""
import asyncio
import threading
import time
import weakref
from typing import Any, Callable, Dict, Optional, TypeVar

import anyio
import anyio.to_thread

from app.core.config import settings
from app.core.logging import logger
from app.documents.embedder import BgeM3Embedder
from app.rag.reranker import BgeReranker

T = TypeVar("T")

_lock = threading.Lock()
_embedder: Optional[BgeM3Embedder] = None
_reranker: Optional[BgeReranker] = None
# One limiter per event loop: Celery tasks run each coroutine in a fresh loop (asyncio.run)
# and a limiter must not be shared across loops.
_limiters: "weakref.WeakKeyDictionary[Any, anyio.CapacityLimiter]" = weakref.WeakKeyDictionary()
_status: Dict[str, Any] = {"ready": False, "error": None, "load_seconds": None}


def get_embedder() -> BgeM3Embedder:
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                _embedder = BgeM3Embedder()
    return _embedder


def get_reranker() -> BgeReranker:
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                _reranker = BgeReranker()
    return _reranker


def _get_limiter() -> anyio.CapacityLimiter:
    loop = asyncio.get_running_loop()
    limiter = _limiters.get(loop)
    if limiter is None:
        limiter = anyio.CapacityLimiter(settings.MODEL_MAX_THREADS)
        _limiters[loop] = limiter
    return limiter


async def run_model(fn: Callable[..., T], *args: Any) -> T:
    """Run a CPU-bound model call in the bounded model thread pool."""
    return await anyio.to_thread.run_sync(fn, *args, limiter=_get_limiter())


def _load_all() -> None:
    get_embedder().load()
    get_reranker().load()
    # One real inference each, so the first request does not pay for lazy initialization.
    get_embedder().encode_batch(["warm-up"])
    if get_reranker().backend == "model":
        get_reranker().score("warm-up", ["warm-up passage"])


async def warm_up_models() -> None:
    """Load both models at startup. Raises in production; elsewhere the error is recorded
    and the readiness probe reports it (requests needing the models will fail loudly)."""
    start = time.perf_counter()
    try:
        await anyio.to_thread.run_sync(_load_all)
    except Exception as e:
        _status.update(ready=False, error=f"{type(e).__name__}: {e}")
        if settings.ENVIRONMENT.strip().lower() == "production":
            raise
        logger.error(f"Model warm-up failed: {e!r}. Retrieval will fail until this is fixed.")
        return
    _status.update(ready=True, error=None, load_seconds=round(time.perf_counter() - start, 2))
    logger.info(
        f"Models ready in {_status['load_seconds']}s: embedder={get_embedder().model_id} "
        f"reranker={get_reranker().model_name} ({get_reranker().backend})"
    )


def model_status() -> Dict[str, Any]:
    return {
        **_status,
        "embed_model": get_embedder().model_id,
        "embed_dimension": get_embedder().dimension,
        "rerank_model": get_reranker().model_name if get_reranker().backend == "model" else "lexical",
    }
