import math
import re
import threading
from typing import Any, List, Optional, Tuple
from app.rag.vector_store import RetrievedChunk
from app.core.logging import logger


class CrossEncoderReranker:
    """
    Dedicated cross-encoder reranking stage. Evaluates query-candidate
    pairs to reorder initial hybrid/RRF candidates by precise relevance.
    """
    def __init__(self, model_name: str = "ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name

    async def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 5,
        min_relevance_threshold: float = 0.20,
    ) -> List[RetrievedChunk]:
        """
        Rerank a bounded candidate pool of retrieved chunks.
        """
        if not candidates:
            return []

        query_tokens = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 2]
        query_text = query.lower()

        scored_candidates: List[Tuple[float, RetrievedChunk]] = []

        for original_rank, chunk in enumerate(candidates):
            content_lower = chunk.content.lower()

            # 1. Exact phrase matching
            phrase_score = 0.0
            if len(query_tokens) >= 2 and query_text in content_lower:
                phrase_score = 0.40

            # 2. Key term coverage (how many unique technical terms appear)
            term_matches = sum(1 for term in set(query_tokens) if term in content_lower)
            term_coverage = (term_matches / len(set(query_tokens))) if query_tokens else 0.5

            # 3. Density: term frequency normalized by chunk length
            total_freq = sum(content_lower.count(term) for term in query_tokens)
            density = min(0.30, total_freq / (len(content_lower.split()) + 1) * 2.0)

            # 4. Section / title alignment
            section_bonus = 0.0
            if chunk.metadata and chunk.metadata.get("section"):
                sec_text = str(chunk.metadata["section"]).lower()
                if any(t in sec_text for t in query_tokens):
                    section_bonus = 0.15

            # 5. First-stage prior (incorporates dense/BM25 initial confidence)
            first_stage_prior = min(0.30, chunk.similarity_score * 0.30)

            # Cross-encoder composite score (0.0 to 1.0)
            cross_score = min(
                1.0,
                (term_coverage * 0.40)
                + phrase_score
                + density
                + section_bonus
                + first_stage_prior
            )

            # Assign updated calibrated score
            chunk.similarity_score = round(cross_score, 4)
            scored_candidates.append((cross_score, chunk))

        # Sort by rerank score descending
        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        reranked_chunks = [
            chunk for score, chunk in scored_candidates
            if score >= min_relevance_threshold
        ]

        logger.debug(
            f"Cross-encoder reranked {len(candidates)} candidates down to {len(reranked_chunks[:top_k])} (top score: {scored_candidates[0][0]:.4f})"
        )

        return reranked_chunks[:top_k]


class RerankerModelError(RuntimeError):
    """The configured reranker model could not be loaded."""


class BgeReranker:
    """
    Cross-encoder reranker backed by BAAI/bge-reranker-v2-m3 (FlagEmbedding FlagReranker, else
    sentence-transformers CrossEncoder), returning normalized (sigmoid) relevance scores in [0, 1].

    Backends (settings.RERANK_BACKEND, never chosen silently): "model", or "lexical" (the
    deterministic CrossEncoderReranker heuristic, for tests). One instance per process
    (app.rag.models.get_reranker); scoring runs in the bounded model thread pool.
    """

    def __init__(self, model_name: Optional[str] = None, backend: Optional[str] = None):
        from app.core.config import settings

        self.model_name = model_name or settings.RERANK_MODEL
        self.backend = backend or settings.RERANK_BACKEND
        if self.backend not in ("model", "lexical"):
            raise RerankerModelError(f"Unknown RERANK_BACKEND {self.backend!r}")
        self._reranker: Any = None
        self._st_cross: Any = None
        self._lexical = CrossEncoderReranker(model_name=self.model_name)
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()  # HF tokenizers are not thread-safe

    @property
    def loaded(self) -> bool:
        return self.backend == "lexical" or self._reranker is not None or self._st_cross is not None

    def load(self) -> None:
        if self.loaded:
            return
        with self._load_lock:
            if self.loaded:
                return
            try:
                from FlagEmbedding import FlagReranker

                logger.info(f"Loading reranker (FlagEmbedding): {self.model_name}")
                self._reranker = FlagReranker(self.model_name, use_fp16=False)
            except Exception as fe_err:
                try:
                    from sentence_transformers import CrossEncoder

                    logger.info(f"Loading reranker (sentence-transformers): {self.model_name}")
                    self._st_cross = CrossEncoder(self.model_name)
                except Exception as st_err:
                    raise RerankerModelError(
                        f"Could not load reranker {self.model_name!r}: FlagEmbedding: {fe_err!r}; "
                        f"sentence-transformers: {st_err!r}"
                    ) from st_err

    def score(self, query: str, passages: List[str]) -> List[float]:
        """Synchronous, CPU-bound relevance scores in [0, 1], one per passage."""
        if not passages:
            return []
        if self.backend != "model":
            raise RerankerModelError("score() needs RERANK_BACKEND=model; the lexical backend only reranks.")
        if not self.loaded:
            self.load()
        pairs = [[query, p] for p in passages]
        if self._reranker is not None:
            with self._infer_lock:
                raw = self._reranker.compute_score(pairs, normalize=True)
            return [float(raw)] if isinstance(raw, (int, float)) else [float(x) for x in raw]
        with self._infer_lock:
            logits = self._st_cross.predict(pairs)
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]

    async def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        """Every candidate scored and sorted (best first), truncated to top_k. Each chunk's
        similarity_score becomes its reranker score; relevance gating is the caller's job."""
        if not candidates:
            return []
        if self.backend == "lexical":
            return await self._lexical.rerank(
                query=query, candidates=candidates, top_k=top_k, min_relevance_threshold=0.0
            )
        from app.rag.models import run_model

        scores = await run_model(self.score, query, [c.content for c in candidates])
        scored = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        out: List[RetrievedChunk] = []
        for sc, ch in scored[:top_k]:
            ch.similarity_score = round(sc, 4)
            out.append(ch)
        return out
