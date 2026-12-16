"""Hybrid retrieval: fusion, full-text query, sessions per leg, model identity, relevance gate."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.rag.models import get_embedder
from app.rag.retriever import (
    EmbeddingModelMismatchError,
    HybridRAGRetriever,
    HybridRetrievedChunk,
    compute_rrf_scores,
    keyword_tsquery,
)


def _make_chunk(cid: str, content: str, page: int = 1, doc_id: str = "doc-1", score: float = 0.5) -> HybridRetrievedChunk:
    return HybridRetrievedChunk(
        chunk_id=cid, document_id=doc_id, filename="Endodontics_Text.pdf", page_number=page, content=content,
        similarity_score=score, chunk_type="text", extractor="pymupdf", heading_path="Ch.7 > Pulpitis",
        citation_label=f"[Endodontics_Text.pdf, p.{page}, text]",
    )


def _session(models=None, rows=None):
    """AsyncSession double: .scalars().all() -> embedding models in scope, .all() -> rows."""
    result = MagicMock()
    result.all.return_value = rows or []
    result.scalars.return_value.all.return_value = models if models is not None else [get_embedder().model_id]
    s = AsyncMock()
    s.execute = AsyncMock(return_value=result)
    return s


class FixedScoreReranker:
    backend = "model"

    def __init__(self, scores):
        self.scores = scores

    async def rerank(self, query, candidates, top_k=5):
        for c in candidates:
            c.similarity_score = self.scores.get(c.chunk_id, 0.0)
        return sorted(candidates, key=lambda c: c.similarity_score, reverse=True)[:top_k]


def test_rrf_ordering_arithmetic():
    fused = compute_rrf_scores([["c1", "c2", "c3"], ["c3", "c1", "c4"]], k=60)
    score_map = dict(fused)
    assert score_map["c1"] == pytest.approx((1.0 / 61.0) + (1.0 / 62.0), rel=1e-6)
    assert score_map["c3"] == pytest.approx((1.0 / 63.0) + (1.0 / 61.0), rel=1e-6)
    assert [cid for cid, _ in fused[:2]] == ["c1", "c3"]


def test_keyword_query_ors_content_words_and_is_always_valid_syntax():
    # plainto_tsquery ANDed every word, so natural questions matched nothing.
    assert keyword_tsquery("What causes the lingering pain in pulpitis?") == "causes | lingering | pain | pulpitis"
    assert keyword_tsquery("NaOCl & EDTA: (irrigation) | !!") == "naocl | edta | irrigation"
    assert keyword_tsquery("what is it?") is None


async def test_full_text_leg_uses_an_or_query_not_plainto():
    s = _session()
    await HybridRAGRetriever(session=s)._sparse_retrieve("what causes pulpitis pain", user_id="u1")
    sql = str(s.execute.await_args.args[0])
    assert "to_tsquery" in sql and "plainto_tsquery" not in sql


async def test_hybrid_retrieval_rrf_rerank_and_top5():
    retriever = HybridRAGRetriever(session=_session(), min_relevance=0.0)
    dense_chunks = [_make_chunk(f"c{i}", f"Generic dental passage {i}", page=i) for i in range(1, 9)]
    dense_chunks[6].content = "Irreversible pulpitis diagnostic criteria: lingering thermal pain and spontaneous pain."
    retriever._dense_retrieve = AsyncMock(return_value=dense_chunks)
    retriever._sparse_retrieve = AsyncMock(return_value=list(reversed(dense_chunks)))

    results = await retriever.retrieve(
        query="irreversible pulpitis diagnostic criteria lingering thermal pain", user_id="user-tenant-A", top_k=5
    )
    assert len(results) == 5
    assert results[0].chunk_id == "c7"
    assert results[0].citation_label == "[Endodontics_Text.pdf, p.7, text]"


async def test_relevance_gate_returns_no_evidence_when_nothing_is_relevant():
    chunks = [_make_chunk("c1", "Orthodontic bracket bonding"), _make_chunk("c2", "Implant torque values")]
    retriever = HybridRAGRetriever(session=_session(), reranker=FixedScoreReranker({"c1": 0.01, "c2": 0.02}),
                                   min_relevance=0.05)
    retriever._dense_retrieve = AsyncMock(return_value=chunks)
    retriever._sparse_retrieve = AsyncMock(return_value=[])
    assert await retriever.retrieve(query="pulpitis", user_id="u1") == []


async def test_relevance_gate_keeps_only_chunks_above_the_threshold():
    chunks = [_make_chunk("c1", "a"), _make_chunk("c2", "b"), _make_chunk("c3", "c")]
    retriever = HybridRAGRetriever(session=_session(),
                                   reranker=FixedScoreReranker({"c1": 0.9, "c2": 0.04, "c3": 0.3}), min_relevance=0.05)
    retriever._dense_retrieve = AsyncMock(return_value=chunks)
    retriever._sparse_retrieve = AsyncMock(return_value=[])
    assert [c.chunk_id for c in await retriever.retrieve(query="q", user_id="u1")] == ["c1", "c3"]


async def test_search_errors_propagate_instead_of_looking_like_no_results():
    s = _session()
    s.execute = AsyncMock(side_effect=RuntimeError("connection reset"))
    with pytest.raises(RuntimeError, match="connection reset"):
        await HybridRAGRetriever(session=s).retrieve(query="pulpitis pain", user_id="u1")


async def test_vectors_from_another_embedding_model_are_refused():
    s = _session(models=["BAAI/bge-small-en-v1.5"])
    with pytest.raises(EmbeddingModelMismatchError):
        await HybridRAGRetriever(session=s).retrieve(query="pulpitis", user_id="u1")


async def test_each_leg_gets_its_own_session_and_they_run_concurrently():
    in_flight, peak, sessions = 0, 0, []

    def factory():
        s = _session()

        async def execute(stmt):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return s.result

        s.result = _session().execute.return_value
        s.execute = execute
        sessions.append(s)
        return s

    await HybridRAGRetriever(session_factory=factory).retrieve(query="pulpitis pain", user_id="u1")
    assert len(sessions) == 2 and sessions[0] is not sessions[1]
    assert peak == 2


async def test_a_single_session_is_never_used_concurrently():
    in_flight, peak = 0, 0
    s = _session()
    result = s.execute.return_value

    async def execute(stmt):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return result

    s.execute = execute
    await HybridRAGRetriever(session=s).retrieve(query="pulpitis pain", user_id="u1")
    assert peak == 1


async def test_every_query_is_tenant_scoped():
    s = _session()
    assert await HybridRAGRetriever(session=s).retrieve(query="irreversible pulpitis", user_id="user-tenant-B") == []
    assert s.execute.await_count == 3  # model check, dense, full-text
    for call in s.execute.await_args_list:
        assert "document_chunks.user_id" in str(call.args[0])


def test_exactly_one_of_session_or_factory():
    with pytest.raises(ValueError):
        HybridRAGRetriever()
    with pytest.raises(ValueError):
        HybridRAGRetriever(session=AsyncMock(), session_factory=AsyncMock)
