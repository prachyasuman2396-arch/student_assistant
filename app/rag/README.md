# Document Retrieval

## Models (one per process)
- Embeddings: `EMBED_MODEL` (`BAAI/bge-m3`, `EMBED_DIMENSION`=1024). Reranker: `RERANK_MODEL`
  (`BAAI/bge-reranker-v2-m3`). `app/rag/models.py` holds one instance of each, loaded and warmed
  up in the app lifespan; `GET /ready` returns 503 until they are loaded.
- Inference is CPU-bound and runs in a thread pool bounded by `MODEL_MAX_THREADS`
  (`run_model`); async code calls `aembed_query` / `aembed_texts` / `aencode_batch`.
- Backends are explicit: `EMBED_BACKEND=model|hash`, `RERANK_BACKEND=model|lexical`. The
  `hash`/`lexical` backends are deterministic test doubles, refused in production. A model
  that fails to load raises (a startup error in production); there is no silent fallback.
- Download the weights with `make models` (~4.3 GB into the Hugging Face cache).

## Model identity
Every chunk stores `embedding_model` and `embedding_dim`. Retrieval refuses (raises
`EmbeddingModelMismatchError` and logs an `ALERT`) when the user's chunks in scope were embedded
by a different model than the query. Changing `EMBED_MODEL` therefore requires re-embedding.

## Pipeline (`HybridRAGRetriever`)
1. **Query encoding**: dense BGE-M3 vector (thread pool).
2. **Candidates, tenant-scoped (`user_id`)**:
   - Dense: pgvector HNSW cosine distance, top `RETRIEVAL_DENSE_TOPK`.
   - Full-text: `content_tsv` (GIN) with `to_tsquery` over OR-joined keywords and `ts_rank_cd`,
     top `RETRIEVAL_SPARSE_TOPK`. (`plainto_tsquery` requires every word to match, which made
     natural-language questions return nothing. This is Postgres full-text ranking, not BM25.)
   - With a `session_factory` the two legs run concurrently on separate sessions; with a single
     `session` they run sequentially. Database errors propagate.
3. **Reciprocal Rank Fusion** (k=60), top `RRF_FUSED_TOPK`.
4. **Cross-encoder rerank** of the fused candidates (normalized scores in [0, 1]).
5. **Relevance gate**: chunks scoring below `RERANK_MIN_SCORE` are dropped. If none remain the
   retriever returns `[]`, the RAG worker reports "no matching passages", and the answer carries
   the evidence note instead of pretending to be grounded.
6. Top `FINAL_TOPK` with citation labels `[{filename}, p.{page}, {chunk_type}]`.

`sparse_values` (BGE-M3 lexical weights) are stored per chunk but not used at query time.

## Quality benchmark
`tests/integration/test_retrieval_quality.py` ingests `tests/fixtures/retrieval_corpus.json`
with the real models into Postgres and checks recall@5 (target 0.9), that unanswerable
questions return no evidence, latency (p50/p95) and memory across 100 requests. Results are
written to `evaluation/results/retrieval_benchmark.json`.

`RERANK_MIN_SCORE=0.01` was calibrated on that corpus: unanswerable questions scored at most
0.0009, the weakest relevant passage 0.077.

Last run (laptop CPU, 2026-12-16): recall@5 1.0 on 23 queries, 6/6 unanswerable questions gated,
single-request latency p50 0.86 s / p95 2.7 s; 100 requests at concurrency 10: RSS flat
(925 → 922 MB), p95 9.5 s (queueing behind per-model inference).

