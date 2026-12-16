import asyncio
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from sqlalchemy import and_, distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.prompts.fencing import fence
from app.core import telemetry
from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.documents.embedder import BgeM3Embedder
from app.prompts.sanitizer import sanitize_untrusted_text
from app.rag.reranker import BgeReranker
from app.rag.vector_store import RetrievedChunk

_KEYWORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it its me of on or please show "
    "tell than that the their them then there these this to was what when where which who why "
    "will with you your explain describe about give list make".split()
)


class EmbeddingModelMismatchError(RuntimeError):
    """Stored vectors in scope were produced by a different embedding model than the query."""


def keyword_tsquery(query: str) -> Optional[str]:
    """OR-joined keywords for to_tsquery. plainto_tsquery ANDs every word, so a
    natural-language question ("what causes pulpitis pain?") matched almost nothing.
    Only [a-z0-9] tokens are kept, so the result is always valid tsquery syntax."""
    words: List[str] = []
    for w in _KEYWORD.findall(query.lower()):
        if len(w) > 1 and w not in _STOPWORDS and w not in words:
            words.append(w)
    return " | ".join(words[:32]) or None


class HybridRetrievedChunk(RetrievedChunk):
    chunk_type: str = "text"
    extractor: str = "pymupdf"
    heading_path: Optional[str] = None
    citation_label: str = ""
    rrf_score: float = 0.0


def compute_rrf_scores(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
) -> List[Tuple[str, float]]:
    """
    Standard Reciprocal Rank Fusion (RRF):
        score(d) = sum_{r in retrievers} 1 / (k + rank_r(d))
    where rank_r(d) is 1-indexed.
    Returns list of (chunk_id, rrf_score) sorted descending.
    """
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank_idx, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank_idx))
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRAGRetriever:
    """
    Hybrid retrieval for one tenant (user_id):
      1. Query embedding (BGE-M3 dense, in the model thread pool).
      2. Candidates: dense pgvector cosine top-N and Postgres full-text (ts_rank_cd over an
         OR-joined keyword query) top-N. With a session_factory both legs run concurrently,
         each on its own session; with a single session they run one after the other.
         Errors propagate: an empty result means "nothing found", never "search failed".
      3. Reciprocal Rank Fusion (k=60) -> top-20.
      4. Cross-encoder rerank (bge-reranker-v2-m3), then the relevance gate: chunks scoring
         below RERANK_MIN_SCORE are dropped, so irrelevant passages never become "evidence".
      5. Top-k with citation_label "[{filename}, p.{page_number}, {chunk_type}]".
    Vectors from a different embedding model than the query's are refused, not mixed.
    """

    def __init__(
        self,
        session: Optional[AsyncSession] = None,
        embedder: Optional[BgeM3Embedder] = None,
        reranker: Optional[BgeReranker] = None,
        session_factory: Optional[Callable[[], AsyncSession]] = None,
        min_relevance: Optional[float] = None,
    ):
        if (session is None) == (session_factory is None):
            raise ValueError("Pass exactly one of session or session_factory.")
        from app.rag.models import get_embedder, get_reranker

        self.session = session
        self.session_factory = session_factory
        self.embedder = embedder or get_embedder()
        self.reranker = reranker or get_reranker()
        self.min_relevance = settings.RERANK_MIN_SCORE if min_relevance is None else min_relevance

    def _leg_session(self) -> AsyncSession:
        """A session for one retrieval leg: fresh from the factory, or the shared one."""
        if self.session_factory is not None:
            return self.session_factory()
        assert self.session is not None
        return self.session

    @traceable(name="step1_query_encoding", run_type="embedding")
    async def _encode_query(self, query: str) -> List[float]:
        return await self.embedder.aembed_query(query)

    async def _release(self, session: AsyncSession) -> None:
        """Return a leg's own session (and its connection) to the pool as soon as the query
        is done, instead of holding it until the request ends. A shared session is left open."""
        if self.session_factory is not None:
            await session.close()

    async def _check_embedding_models(
        self, session: AsyncSession, user_id: str, doc_ids: Optional[List[str]]
    ) -> None:
        stmt = select(distinct(DocumentChunk.embedding_model)).where(
            and_(DocumentChunk.user_id == user_id, DocumentChunk.dense_embedding.isnot(None))
        )
        if doc_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(doc_ids))
        models = {m for m in (await session.execute(stmt)).scalars().all()}
        foreign = models - {self.embedder.model_id}
        if foreign:
            logger.error(
                "ALERT embedding model mismatch: user=%s stored=%s query_model=%s. Re-embed these "
                "documents; retrieval is refused rather than mixing vector spaces.",
                user_id, sorted(str(m) for m in foreign), self.embedder.model_id,
            )
            raise EmbeddingModelMismatchError(
                f"Stored chunks use {sorted(str(m) for m in foreign)}, query uses {self.embedder.model_id!r}."
            )

    @traceable(name="step2_dense_retrieval", run_type="retriever")
    async def _dense_retrieve(
        self,
        query_dense: List[float],
        user_id: str,
        doc_ids: Optional[List[str]] = None,
        top_k: int = settings.RETRIEVAL_DENSE_TOPK,
    ) -> List[HybridRetrievedChunk]:
        if not user_id:
            return []

        session = self._leg_session()
        try:
            await self._check_embedding_models(session, user_id, doc_ids)
            return await self._dense_query(session, query_dense, user_id, doc_ids, top_k)
        finally:
            await self._release(session)

    async def _dense_query(
        self, session: AsyncSession, query_dense: List[float], user_id: str, doc_ids: Optional[List[str]], top_k: int
    ) -> List[HybridRetrievedChunk]:
        cosine_dist = DocumentChunk.dense_embedding.cosine_distance(query_dense)
        stmt = (
            select(
                DocumentChunk,
                Document.filename,
                cosine_dist.label("distance"),
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                and_(
                    DocumentChunk.user_id == user_id,
                    Document.user_id == user_id,
                    DocumentChunk.dense_embedding.isnot(None),
                    DocumentChunk.embedding_model == self.embedder.model_id,
                )
            )
        )
        if doc_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(doc_ids))

        stmt = stmt.order_by(cosine_dist.asc()).limit(top_k)

        rows = (await session.execute(stmt)).all()

        out: List[HybridRetrievedChunk] = []
        for chunk_obj, filename, dist in rows:
            sim = max(0.0, min(1.0, 1.0 - float(dist or 0.0)))
            out.append(self._to_hybrid_chunk(chunk_obj, filename, score=sim))
        return out

    @traceable(name="step2_fulltext_retrieval", run_type="retriever")
    async def _sparse_retrieve(
        self,
        query: str,
        user_id: str,
        doc_ids: Optional[List[str]] = None,
        top_k: int = settings.RETRIEVAL_SPARSE_TOPK,
    ) -> List[HybridRetrievedChunk]:
        keywords = keyword_tsquery(query) if user_id else None
        if not keywords:
            return []

        ts_query = func.to_tsquery("english", keywords)
        ts_rank = func.ts_rank_cd(DocumentChunk.content_tsv, ts_query)

        stmt = (
            select(
                DocumentChunk,
                Document.filename,
                ts_rank.label("text_rank"),
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                and_(
                    DocumentChunk.user_id == user_id,
                    Document.user_id == user_id,
                    DocumentChunk.content_tsv.op("@@")(ts_query),
                )
            )
        )
        if doc_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(doc_ids))

        stmt = stmt.order_by(ts_rank.desc()).limit(top_k)

        session = self._leg_session()
        try:
            rows = (await session.execute(stmt)).all()
        finally:
            await self._release(session)
        out: List[HybridRetrievedChunk] = []
        for chunk_obj, filename, text_rank in rows:
            out.append(self._to_hybrid_chunk(chunk_obj, filename, score=float(text_rank or 0.0)))
        return out

    @staticmethod
    def _to_hybrid_chunk(
        chunk_obj: DocumentChunk,
        filename: str,
        score: float,
    ) -> HybridRetrievedChunk:
        ctype = getattr(chunk_obj, "chunk_type", None) or "text"
        ext = getattr(chunk_obj, "extractor", None) or "pymupdf"
        hpath = getattr(chunk_obj, "heading_path", None) or getattr(chunk_obj, "section_title", None)
        citation = f"[{filename}, p.{chunk_obj.page_number}, {ctype}]"
        return HybridRetrievedChunk(
            chunk_id=chunk_obj.id,
            document_id=chunk_obj.document_id,
            filename=filename,
            page_number=chunk_obj.page_number,
            content=sanitize_untrusted_text(chunk_obj.content),
            similarity_score=round(score, 4),
            metadata=chunk_obj.chunk_metadata or {},
            parent_chunk_id=chunk_obj.parent_chunk_id,
            section_title=chunk_obj.section_title,
            chunk_type=ctype,
            extractor=ext,
            heading_path=hpath,
            citation_label=citation,
        )

    @traceable(name="step3_rrf_fusion", run_type="chain")
    def _fuse_rrf(
        self,
        dense_candidates: List[HybridRetrievedChunk],
        sparse_candidates: List[HybridRetrievedChunk],
        k: int = settings.RRF_K,
        fused_top_k: int = settings.RRF_FUSED_TOPK,
    ) -> List[HybridRetrievedChunk]:
        by_id: Dict[str, HybridRetrievedChunk] = {}
        for c in dense_candidates + sparse_candidates:
            if c.chunk_id not in by_id:
                by_id[c.chunk_id] = c

        dense_ids = [c.chunk_id for c in dense_candidates]
        sparse_ids = [c.chunk_id for c in sparse_candidates]
        fused_ranks = compute_rrf_scores([dense_ids, sparse_ids], k=k)

        fused_chunks: List[HybridRetrievedChunk] = []
        for cid, rrf_sc in fused_ranks[:fused_top_k]:
            ch = by_id[cid]
            ch.rrf_score = round(rrf_sc, 6)
            fused_chunks.append(ch)
        return fused_chunks

    @traceable(name="step4_cross_encoder_rerank", run_type="chain")
    async def _rerank_candidates(
        self,
        query: str,
        candidates: List[HybridRetrievedChunk],
        top_k: int = settings.FINAL_TOPK,
    ) -> List[HybridRetrievedChunk]:
        reranked = await self.reranker.rerank(query=query, candidates=candidates, top_k=top_k)
        relevant = [c for c in reranked if c.similarity_score >= self.min_relevance]
        if reranked and not relevant:
            logger.info(
                f"Relevance gate: none of {len(reranked)} candidates reached {self.min_relevance} "
                f"(best {reranked[0].similarity_score}); returning no evidence."
            )
        return relevant[:top_k]  # type: ignore[return-value]

    @traceable(name="hybrid_rag_retrieve", run_type="retriever")
    async def retrieve(
        self,
        query: str,
        user_id: str,
        document_id: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        top_k: int = settings.FINAL_TOPK,
    ) -> List[HybridRetrievedChunk]:
        """
        Execute the full 6-step hybrid retrieval pipeline for a tenant `user_id`.
        """
        if not user_id:
            raise ValueError("user_id is required for tenant-isolated retrieval.")

        scoped_doc_ids = list(doc_ids) if doc_ids else ([document_id] if document_id else None)

        # Step 1: Query encoding (dense only; full-text search covers the lexical side)
        query_dense = await self._encode_query(query)

        # Step 2: dense + full-text candidates. Concurrent only with one session per leg:
        # an AsyncSession must never be used by two coroutines at once.
        dense_leg = self._dense_retrieve(
            query_dense=query_dense, user_id=user_id, doc_ids=scoped_doc_ids, top_k=settings.RETRIEVAL_DENSE_TOPK
        )
        text_leg = self._sparse_retrieve(
            query=query, user_id=user_id, doc_ids=scoped_doc_ids, top_k=settings.RETRIEVAL_SPARSE_TOPK
        )
        if self.session_factory is not None:
            dense_candidates, sparse_candidates = await asyncio.gather(dense_leg, text_leg)
        else:
            dense_candidates = await dense_leg
            sparse_candidates = await text_leg

        if not dense_candidates and not sparse_candidates:
            telemetry.record_retrieval(hit=False)
            return []

        # Step 3: RRF fusion (top-20)
        fused = self._fuse_rrf(
            dense_candidates=dense_candidates,
            sparse_candidates=sparse_candidates,
            k=settings.RRF_K,
            fused_top_k=settings.RRF_FUSED_TOPK,
        )

        # Step 4 & 5: Cross-encoder rerank and truncate to top-5
        final_chunks = await self._rerank_candidates(
            query=query,
            candidates=fused,
            top_k=min(top_k, settings.FINAL_TOPK),
        )
        telemetry.record_retrieval(hit=bool(final_chunks))
        return final_chunks

    @staticmethod
    def format_context_block(chunks: List[HybridRetrievedChunk]) -> str:
        """
        Step 6 helper: builds sanitized context block with explicit citation tags.
        """
        if not chunks:
            return ""
        lines = []
        for ch in chunks:
            label = ch.citation_label or f"[{ch.filename}, p.{ch.page_number}, {ch.chunk_type}]"
            heading = f" | Heading: {ch.heading_path}" if ch.heading_path else ""
            lines.append(fence("document_excerpt", sanitize_untrusted_text(ch.content), source=f"{label}{heading}"))
        return "\n\n".join(lines)
