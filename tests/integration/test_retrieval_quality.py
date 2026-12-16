"""Retrieval quality, relevance gating, latency and memory with the real models and pgvector.

Needs Postgres (migrated to head) and the BGE-M3 / bge-reranker-v2-m3 weights in the local
Hugging Face cache (`make models`). Run: pytest -m integration --integration
Writes evaluation/results/retrieval_benchmark.json (recall@5, p50/p95 latency, RSS).
"""
import asyncio
import gc
import json
import os
import resource
import statistics
import sys
import time
import uuid
from pathlib import Path

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.db.models.user import User
from app.documents.embedder import BgeM3Embedder
from app.rag.reranker import BgeReranker
from app.rag.retriever import HybridRAGRetriever

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
CORPUS = json.loads((ROOT / "tests/fixtures/retrieval_corpus.json").read_text())
RESULTS = ROOT / "evaluation/results/retrieval_benchmark.json"
RECALL_AT_5_TARGET = 0.9
HF_CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"


def _models_cached() -> bool:
    return all((HF_CACHE / f"models--{m.replace('/', '--')}").exists() for m in (settings.EMBED_MODEL, settings.RERANK_MODEL))


if not _models_cached():
    pytestmark = [pytestmark, pytest.mark.skip(reason="model weights not in the local cache: run `make models`")]


def _rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024  # bytes on macOS, KiB on Linux


def _current_rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        return _rss_mb()


@pytest.fixture(scope="module")
def models():
    embedder, reranker = BgeM3Embedder(backend="model"), BgeReranker(backend="model")
    embedder.load()
    reranker.load()
    return embedder, reranker


@pytest.fixture
async def corpus(models):
    """One user with the fixture corpus ingested (real embeddings); removed afterwards."""
    embedder, _ = models
    engine = create_async_engine(settings.DATABASE_URL)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    user_id = str(uuid.uuid4())
    async with maker() as s:
        s.add(User(id=user_id, email=f"retrieval-{user_id}@test.invalid", hashed_password="x", full_name="R"))
        await s.flush()
        for filename, passages in CORPUS["documents"].items():
            doc = Document(id=str(uuid.uuid4()), user_id=user_id, filename=filename, file_path=f"/dev/null/{filename}",
                           status="ready", embedding_model=embedder.model_id, embedding_dimension=embedder.dimension)
            s.add(doc)
            await s.flush()
            dense, sparse = await embedder.aencode_batch([p["text"] for p in passages])
            for i, (p, vec, sp) in enumerate(zip(passages, dense, sparse)):
                s.add(DocumentChunk(
                    id=str(uuid.uuid4()), document_id=doc.id, user_id=user_id, chunk_index=i,
                    page_number=p["page"], content=p["text"], content_hash=uuid.uuid4().hex,
                    chunk_metadata={"fixture_id": p["id"]}, dense_embedding=vec,
                    embedding_model=embedder.model_id, embedding_dim=len(vec),
                    sparse_values={str(k): v for k, v in sp.items()},
                ))
        await s.commit()
    yield {"user_id": user_id, "maker": maker}
    async with maker() as s:
        await s.execute(delete(User).where(User.id == user_id))
        await s.commit()
    await engine.dispose()


def _retriever(models, maker, sessions):
    embedder, reranker = models

    def factory():
        session = maker()
        sessions.append(session)
        return session

    return HybridRAGRetriever(session_factory=factory, embedder=embedder, reranker=reranker)


async def _close(sessions):
    for s in sessions:
        await s.close()
    sessions.clear()


async def test_recall_at_5_gate_and_latency(models, corpus):
    sessions: list = []
    retriever = _retriever(models, corpus["maker"], sessions)
    hits, latencies, misses = 0.0, [], []
    for item in CORPUS["queries"]:
        start = time.perf_counter()
        chunks = await retriever.retrieve(query=item["q"], user_id=corpus["user_id"], top_k=5)
        latencies.append((time.perf_counter() - start) * 1000)
        found = {c.metadata.get("fixture_id") for c in chunks}
        hit = sum(1 for r in item["relevant"] if r in found) / len(item["relevant"])
        hits += hit
        if hit < 1:
            misses.append(item["q"])
        await _close(sessions)

    recall = hits / len(CORPUS["queries"])
    gated = []
    for q in CORPUS["unanswerable"]:
        chunks = await retriever.retrieve(query=q, user_id=corpus["user_id"], top_k=5)
        gated.append(not chunks)
        await _close(sessions)

    q = statistics.quantiles(latencies, n=20)
    report = {
        "recall_at_5": round(recall, 3), "target": RECALL_AT_5_TARGET, "queries": len(latencies),
        "missed": misses, "unanswerable_gated": f"{sum(gated)}/{len(gated)}",
        "rerank_min_score": settings.RERANK_MIN_SCORE,
        "latency_ms": {"p50": round(statistics.median(latencies), 1), "p95": round(q[18], 1), "max": round(max(latencies), 1)},
        "embed_model": models[0].model_id, "rerank_model": models[1].model_name,
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    RESULTS.write_text(json.dumps({**existing, "quality": report}, indent=2) + "\n")
    print("\nretrieval quality:", json.dumps(report))

    assert recall >= RECALL_AT_5_TARGET, report
    assert all(gated), report  # nothing in the corpus answers these: no evidence, no false grounding


async def test_memory_is_constant_across_100_requests(models, corpus):
    sessions: list = []
    retriever = _retriever(models, corpus["maker"], sessions)
    queries = [item["q"] for item in CORPUS["queries"]]
    sem = asyncio.Semaphore(10)
    latencies: list = []

    async def one(i):
        async with sem:
            start = time.perf_counter()
            await retriever.retrieve(query=queries[i % len(queries)], user_id=corpus["user_id"], top_k=5)
            latencies.append((time.perf_counter() - start) * 1000)

    await asyncio.gather(*(one(i) for i in range(10)))  # warm-up: allocator and caches settle
    await _close(sessions)
    gc.collect()
    samples = [_current_rss_mb()]
    for batch in range(4):  # 100 requests, 10 concurrent, sampled every 25
        await asyncio.gather(*(one(i) for i in range(batch * 25, (batch + 1) * 25)))
        await _close(sessions)
        gc.collect()
        samples.append(_current_rss_mb())

    growth = samples[-1] - samples[0]
    q = statistics.quantiles(latencies[10:], n=20)
    report = {
        "requests": 100, "concurrency": 10, "rss_mb_samples": [round(x, 1) for x in samples],
        "rss_growth_mb": round(growth, 1),
        "latency_ms": {"p50": round(statistics.median(latencies[10:]), 1), "p95": round(q[18], 1)},
    }
    existing = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    RESULTS.write_text(json.dumps({**existing, "load": report}, indent=2) + "\n")
    print("\nretrieval load:", json.dumps(report))
    # Models are loaded once; per-request allocations must be released. (Previously every
    # request built new embedder/reranker objects; with lazily loaded weights that is ~2 GB each.)
    assert growth < 100, report
