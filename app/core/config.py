import os
from typing import List, Literal, Optional, Union
from urllib.parse import urlsplit

from pydantic import field_validator, model_validator
from sqlalchemy.engine import make_url
from pydantic_settings import BaseSettings, SettingsConfigDict


# Secrets that ship in this repo (defaults and .env.example). Never valid outside development.
INSECURE_DEFAULT_SECRETS = frozenset({
    "default-insecure-secret-key-change-in-production-12345",
    "replace-this-with-a-secure-random-secret-key-in-production",
})
DEVELOPMENT_ENVIRONMENTS = frozenset({"development", "dev", "local", "test"})
# Passwords that ship in examples and old compose files; never valid outside development.
INSECURE_DEFAULT_DB_PASSWORDS = frozenset({"", "postgres", "postgrespassword", "password", "change-me"})
MIN_JWT_SECRET_BYTES = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # APP_ENV_FILE="" disables the .env file (the test suite does this, so a developer's
        # local .env can never change what the tests see).
        env_file=os.getenv("APP_ENV_FILE", ".env") or None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "AI Student Study & Research Assistant"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False
    PORT: int = 8000
    HOST: str = "0.0.0.0"
    CORS_ORIGINS: Union[List[str], str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8000",
    ]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",")]
        elif isinstance(v, str):
            import json
            try:
                return json.loads(v)
            except Exception:
                return [v]
        return v

    @model_validator(mode="after")
    def _no_wildcard_cors_with_credentials(self) -> "Settings":
        # The API always allows credentials (refresh cookie), so "*" would let any site use it.
        if any(o.strip() == "*" for o in self.CORS_ORIGINS):
            raise ValueError("CORS_ORIGINS must list explicit origins; '*' is not allowed with credentials.")
        return self

    @model_validator(mode="after")
    def _refuse_insecure_secrets_outside_development(self) -> "Settings":
        if self.ENVIRONMENT.strip().lower() in DEVELOPMENT_ENVIRONMENTS:
            return self
        secret = self.JWT_SECRET_KEY or ""
        if secret in INSECURE_DEFAULT_SECRETS or len(secret.encode("utf-8")) < MIN_JWT_SECRET_BYTES:
            raise ValueError(
                f"JWT_SECRET_KEY must be set to a unique secret of at least {MIN_JWT_SECRET_BYTES} bytes "
                f"when ENVIRONMENT={self.ENVIRONMENT!r}. Generate one with: "
                "python -c 'import secrets; print(secrets.token_urlsafe(48))'"
            )
        return self

    @model_validator(mode="after")
    def _refuse_insecure_infrastructure_outside_development(self) -> "Settings":
        if self.S3_ENDPOINT_URL or self.S3_BUCKET:
            # The ingestion worker reads uploads from the shared UPLOAD_STORAGE_DIR volume;
            # there is no authenticated object-storage backend (see docs/FOLLOWUPS.md).
            raise ValueError(
                "S3_ENDPOINT_URL/S3_BUCKET are set, but object storage is not supported. Unset them; "
                "uploads are stored in UPLOAD_STORAGE_DIR, which the API and worker must share."
            )
        if self.EMBED_BACKEND not in ("model", "hash") or self.RERANK_BACKEND not in ("model", "lexical"):
            raise ValueError("EMBED_BACKEND must be 'model' or 'hash'; RERANK_BACKEND must be 'model' or 'lexical'.")
        if self.ENVIRONMENT.strip().lower() in DEVELOPMENT_ENVIRONMENTS:
            return self
        for name in ("DATABASE_URL", "DATABASE_SYNC_URL"):
            password = make_url(getattr(self, name)).password or ""
            if password in INSECURE_DEFAULT_DB_PASSWORDS or len(password) < 16:
                raise ValueError(
                    f"{name} must use a unique database password of at least 16 characters "
                    f"when ENVIRONMENT={self.ENVIRONMENT!r}."
                )
        for name in ("REDIS_URL", "CELERY_BROKER_URL", "CELERY_RESULT_BACKEND"):
            if not urlsplit(getattr(self, name)).password:
                raise ValueError(
                    f"{name} must include the Redis password (redis://:PASSWORD@host:6379/0) "
                    f"when ENVIRONMENT={self.ENVIRONMENT!r}."
                )
        if self.EMBED_BACKEND != "model" or self.RERANK_BACKEND != "model":
            raise ValueError(
                f"EMBED_BACKEND and RERANK_BACKEND must be 'model' when ENVIRONMENT={self.ENVIRONMENT!r}; "
                "the hash/lexical backends are for tests only."
            )
        return self

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgrespassword@localhost:5432/dental_agent_db"
    DATABASE_SYNC_URL: str = "postgresql+psycopg://postgres:postgrespassword@localhost:5432/dental_agent_db"

    # Security
    JWT_SECRET_KEY: str = "default-insecure-secret-key-change-in-production-12345"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15  # short-lived; renewed via the refresh cookie
    REFRESH_TOKEN_EXPIRE_DAYS: int = 14
    REFRESH_COOKIE_NAME: str = "sa_refresh"
    REFRESH_COOKIE_SECURE: Optional[bool] = None  # None = Secure everywhere except development
    REFRESH_COOKIE_SAMESITE: Literal["lax", "strict", "none"] = "strict"  # API and UI must be same-site

    # Abuse protection (Redis-backed; see app/core/rate_limit.py)
    REDIS_URL: str = "redis://redis:6379/0"
    TRUST_PROXY_HEADERS: bool = False  # only behind a proxy that overwrites X-Forwarded-For
    GUEST_CHAT_ENABLED: bool = False   # anonymous chat; tightly IP-limited when on
    RATE_LIMIT_CHAT_PER_MINUTE_USER: int = 20
    RATE_LIMIT_CHAT_PER_MINUTE_IP: int = 60
    RATE_LIMIT_GUEST_CHAT_PER_HOUR_IP: int = 10
    RATE_LIMIT_AUTH_PER_MINUTE_IP: int = 10
    RATE_LIMIT_UPLOAD_PER_HOUR_USER: int = 20
    RATE_LIMIT_STUDY_PER_MINUTE_USER: int = 30
    RATE_LIMIT_MCP_PER_MINUTE_USER: int = 30
    RATE_LIMIT_WEB_RESEARCH_PER_MINUTE_USER: int = 10
    RATE_LIMIT_CONSOLIDATION_PER_HOUR_USER: int = 5
    LOGIN_MAX_FAILURES: int = 5
    LOGIN_LOCKOUT_MINUTES: int = 15
    PASSWORD_MIN_LENGTH: int = 12

    # Cost limits: server-side ceilings for everything an LLM or client can choose
    LLM_MAX_TOKENS_PER_REQUEST: int = 60000
    LLM_MAX_OUTPUT_TOKENS_PER_CALL: int = 4096
    USER_DAILY_TOKEN_BUDGET: int = 400000
    MAX_MCQ_COUNT: int = 20
    MAX_FLASHCARD_COUNT: int = 30
    MAX_RETRIEVAL_TOP_K: int = 20
    MAX_RESEARCH_RESULTS: int = 10
    MAX_WEB_SUB_QUERIES: int = 4
    MAX_UPLOAD_PAGES: int = 600
    MAX_VISION_PAGES_PER_DOCUMENT: int = 25
    # Agent graph: overall time limit for executing a plan's tasks (remaining tasks are cancelled).
    AGENT_REQUEST_DEADLINE_SECONDS: float = 90.0
    # Conversation history given to the planner and workers each turn (older turns are summarized).
    HISTORY_TOKEN_BUDGET: int = 1500
    # LLM provider circuit breaker (shared across requests).
    LLM_BREAKER_FAILURE_THRESHOLD: int = 3
    LLM_BREAKER_COOLDOWN_SECONDS: float = 30.0
    # Graph checkpointer (AsyncPostgresSaver) connection pool.
    CHECKPOINT_POOL_SIZE: int = 10
    CHECKPOINT_CONNECT_TIMEOUT_SECONDS: float = 10.0

    # LLM Providers
    DEFAULT_LLM_PROVIDER: str = "groq"
    ENABLE_GEMINI: bool = True

    # Groq Settings
    GROQ_API_KEY: str = ""
    # Checked against the providers' model lists at startup (app/llm/catalog.py). Defaults are
    # production (non-preview) models as of 2026-12; Groq retired llama-3.x on free/dev tiers.
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    # gpt-oss models reason before answering; the reasoning uses completion tokens.
    GROQ_REASONING_MODEL_PREFIXES: tuple = ("openai/gpt-oss",)
    GROQ_REASONING_EFFORT: str = "low"
    GROQ_REASONING_TOKEN_HEADROOM: int = 1024
    GROQ_FAST_MODEL: str = "openai/gpt-oss-20b"
    GROQ_MAX_RETRIES: int = 3
    GROQ_TIMEOUT_SECONDS: float = 30.0

    # Gemini Settings
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.8-flash"
    GEMINI_FLASH_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_MAX_RETRIES: int = 3
    # Per call (the router enforces it and falls back). 30 s: during a live 503 spell a 60 s limit
    # made every degraded Gemini call cost a minute before the fallback answered in ~1 s.
    GEMINI_TIMEOUT_SECONDS: float = 30.0

    # Multi-Extractor & Hybrid RAG Settings
    PYMUPDF_DPI: int = 200
    TRIAGE_SCANNED_WORD_FLOOR: int = 50
    TRIAGE_SCANNED_WORD_RATIO: float = 0.15
    TRIAGE_SCANNED_IMAGE_COVERAGE_PCT: float = 60.0
    EXTRACTION_CONCURRENCY: int = 3
    EXTRACTION_THREAD_POOL_SIZE: int = 4
    # The one embedding config. Stored vectors are tagged with EMBED_MODEL and dimension;
    # retrieval refuses to mix models. The database columns are vector(1024) (migration 010).
    EMBED_MODEL: str = "BAAI/bge-m3"
    EMBED_DIMENSION: int = 1024
    EMBED_BATCH_SIZE: int = 16
    EMBED_USE_ONNX: bool = False
    # "model" loads EMBED_MODEL / RERANK_MODEL. "hash" / "lexical" are deterministic test
    # backends: explicit only, refused in production, and tagged so their vectors never mix.
    EMBED_BACKEND: str = "model"
    RERANK_BACKEND: str = "model"
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
    # Normalized (sigmoid) bge-reranker-v2-m3 score a chunk must reach to count as evidence.
    # Calibrated on tests/fixtures/retrieval_corpus.json: unanswerable questions scored at most
    # 0.0009, the weakest truly relevant passage 0.077. Recalibrate if the model changes.
    RERANK_MIN_SCORE: float = 0.01
    # Threads for embedding/reranking (CPU-bound; keeps the event loop free).
    MODEL_MAX_THREADS: int = 2
    RETRIEVAL_DENSE_TOPK: int = 50
    RETRIEVAL_SPARSE_TOPK: int = 50
    RRF_K: int = 60
    RRF_FUSED_TOPK: int = 20
    FINAL_TOPK: int = 5
    GEMINI_VISION_MODEL: str = "gemini-3.8-flash"  # gemini-1.5-pro is no longer offered
    GEMINI_VISION_MAX_RETRIES: int = 2
    TABLE_EXTRACTOR: str = "docling"  # docling | marker | unstructured

    # Async Ingestion & Object Storage (Celery / Redis / S3)
    CELERY_BROKER_URL: str = "redis://redis:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://redis:6379/0"
    # Not supported: setting either refuses startup (see _refuse_insecure_infrastructure_outside_development).
    S3_ENDPOINT_URL: str = ""
    S3_BUCKET: str = ""
    S3_ACCESS_KEY: str = ""
    S3_SECRET_KEY: str = ""
    USE_ASYNC_INGESTION: bool = True

    # Operations (Phase 7.2). Logs: "json" (one JSON object per line) or "text".
    LOG_FORMAT: str = "json"
    OTEL_SERVICE_NAME: str = "student-assistant-api"
    OTEL_EXPORTER_OTLP_ENDPOINT: str = ""  # e.g. http://otel-collector:4318/v1/traces
    # LLM prices for cost metrics: {"model-id": [usd_per_1M_input, usd_per_1M_output]}.
    # Empty by default: unpriced models report tokens and a cost of 0.
    LLM_PRICING_JSON: str = "{}"

    # LangSmith Observability
    LANGSMITH_TRACING: bool = True
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_PROJECT: str = "student_assistant"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"

    # Normalized Memory & Consolidation Pipeline
    SEMANTIC_DEDUP_COSINE: float = 0.92
    SEMANTIC_MERGE_COSINE: float = 0.95
    PROCEDURAL_DEDUP_COSINE: float = 0.88
    SEMANTIC_ARCHIVE_CONFIDENCE: float = 0.05
    SEMANTIC_ARCHIVE_MIN_RECALL: int = 2
    SEMANTIC_ARCHIVE_AGE_DAYS: int = 90
    TAU_PREFERENCE: float = 180.0
    TAU_GOAL: float = 60.0
    TAU_KNOWLEDGE_STATE: float = 30.0
    TAU_PROFILE_FACT: float = 365.0
    CONSOLIDATION_HOURLY_USER_CAP: int = 50
    # A consolidation job type runs at most once at a time; the lock expires after this.
    CONSOLIDATION_LOCK_TTL_SECONDS: int = 3600
    # Database connections per Celery worker process (one engine per process).
    WORKER_DB_POOL_SIZE: int = 2
    # Ingestion recovery: documents queued/processing longer than this are re-queued by the
    # reconciler, at most DOC_MAX_RECOVERY_ATTEMPTS times, then marked failed.
    DOC_STUCK_TTL_MINUTES: int = 30
    DOC_MAX_RECOVERY_ATTEMPTS: int = 3
    INGESTION_MAX_RETRIES: int = 3
    # Per-user upload limits (checked before a new document is stored).
    USER_STORAGE_QUOTA_MB: int = 500
    USER_MAX_DOCUMENTS: int = 200
    PROCEDURAL_MIN_SUPPORT: int = 3
    PROCEDURAL_BACKTEST_WINDOW: int = 5
    PROCEDURAL_BACKTEST_PASS: int = 3
    MEMORY_RETRIEVAL_TOPK: int = 5
    CELERY_BEAT_SCHEDULE_PATH: str = "app/memory/consolidation/beat_schedule.py"
    # Cosine similarity a memory needs to be used for a query (and counted as recalled).
    MEMORY_MIN_SIMILARITY: float = 0.3
    # bge-reranker score a goal/fact memory needs to be used for a query. Dense cosine does not
    # separate related from unrelated memories (0.38-0.68 vs 0.31-0.48 measured); the reranker
    # does (>= 0.0014 vs <= 0.0002). Recalibrate if the reranker model changes.
    MEMORY_RERANK_MIN_SCORE: float = 0.0005
    # Retention: raw episodic events and archived (forgotten) memories are deleted after this.
    EPISODIC_EVENT_RETENTION_DAYS: int = 365
    MEMORY_ARCHIVE_RETENTION_DAYS: int = 730

    # Web Worker Settings
    WEB_WORKER_ENABLED: bool = True
    WEB_WORKER_MAX_URLS_PER_QUERY: int = 5
    WEB_WORKER_MAX_FETCH_MB: int = 10
    WEB_WORKER_FETCH_TIMEOUT_S: float = 30.0
    # Page fetches in flight per process (each domain is also limited to one at a time).
    WEB_WORKER_MAX_CONCURRENT_FETCHES: int = 6
    # Whole-invocation budget; the worker returns what it has when it runs out. Keep it
    # below the orchestrator's per-task timeout (60 s).
    WEB_WORKER_TIME_BUDGET_S: float = 40.0
    # Off by default: browsers resolve DNS themselves, so their requests cannot be IP-pinned.
    WEB_WORKER_PLAYWRIGHT_ENABLED: bool = False
    WEB_WORKER_PLAYWRIGHT_MAX_PER_INVOCATION: int = 1
    WEB_WORKER_RELEVANCE_FLOOR: float = 0.55
    WEB_WORKER_CREDIBILITY_FLOOR: float = 3.0
    WEB_WORKER_FRESHNESS_STALE_DAYS: int = 540
    WEB_WORKER_MAX_CARDS_PER_SOURCE: int = 3
    WEB_WORKER_MAX_CARDS_PER_INVOCATION: int = 10
    WEB_WORKER_LLM_VIRTUAL_MODEL: str = "web_compression"
    WEB_WORKER_PER_USER_DAILY_CAP: int = 50
    WEB_WORKER_SEARCH_PROVIDER: str = "tavily"  # tavily | brave | serper
    WEB_WORKER_CORROBORATION_COSINE: float = 0.85
    WEB_CACHE_TTL_NEWS_S: int = 3600
    WEB_CACHE_TTL_GUIDELINE_S: int = 604800
    WEB_CACHE_TTL_FOUNDATIONAL_S: int = 2592000
    BRAVE_SEARCH_API_KEY: str = ""
    SERPER_API_KEY: str = ""
    SUPPORT_EMAIL: str = "contact@yourdomain.edu"

    # Document RAG Settings
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    MAX_UPLOAD_SIZE_MB: int = 25
    UPLOAD_STORAGE_DIR: str = "./uploads"

    # Scholarly & Web Research
    NCBI_API_KEY: str = ""
    EUROPE_PMC_BASE_URL: str = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    CROSSREF_BASE_URL: str = "https://api.crossref.org"
    TAVILY_API_KEY: str = ""
    RESEARCH_MAX_RESULTS: int = 5


settings = Settings()
