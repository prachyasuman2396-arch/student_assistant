"""Models are shared by every request: concurrent calls must not use one model at once
(HF fast tokenizers raise 'Already borrowed'), and retrieval must not hold DB connections."""
import asyncio
import threading
import time
from unittest.mock import AsyncMock, MagicMock

import numpy as np

from app.documents.embedder import BgeM3Embedder
from app.rag import models
from app.rag.reranker import BgeReranker
from app.rag.retriever import HybridRAGRetriever


class NotThreadSafe:
    """Mimics a HF fast tokenizer: raises if two threads enter at once."""

    def __init__(self):
        self.busy = threading.Lock()

    def enter(self):
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("Already borrowed")
        time.sleep(0.02)
        self.busy.release()


async def test_concurrent_embedding_calls_never_share_the_model():
    guard = NotThreadSafe()
    flag = MagicMock()

    def encode(texts, **kw):
        guard.enter()
        return {"dense_vecs": [np.zeros(4) for _ in texts], "lexical_weights": [{} for _ in texts]}

    flag.encode = encode
    e = BgeM3Embedder(backend="model", dimension=4)
    e._flag_model = flag
    await asyncio.gather(*(e.aembed_query(f"q{i}") for i in range(8)))


async def test_concurrent_rerank_calls_never_share_the_model():
    guard = NotThreadSafe()
    r = BgeReranker(backend="model")
    r._reranker = MagicMock()

    def compute(pairs, normalize=True):
        guard.enter()
        return [0.5] * len(pairs)

    r._reranker.compute_score = compute
    await asyncio.gather(*(models.run_model(r.score, "q", ["a", "b"]) for _ in range(8)))


def test_warm_up_works_with_the_test_backends():
    models._load_all()  # hash / lexical backends in unit tests: must not touch a real model


async def test_leg_sessions_are_released_right_after_their_query():
    result = MagicMock()
    result.all.return_value = []
    result.scalars.return_value.all.return_value = [models.get_embedder().model_id]
    sessions = []

    def factory():
        s = AsyncMock()
        s.execute = AsyncMock(return_value=result)
        sessions.append(s)
        return s

    await HybridRAGRetriever(session_factory=factory).retrieve(query="pulpitis pain", user_id="u1")
    assert sessions and all(s.close.await_count >= 1 for s in sessions)
