from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class WebQuery(BaseModel):
    original_query: str
    sub_queries: List[str] = Field(default_factory=list, max_length=4)
    user_id: str
    conversation_id: str = ""
    preferred_language: str = "en"


class WebSearchHit(BaseModel):
    url: str
    title: str = ""
    snippet: str = ""
    search_provider: str = "tavily"


class FetchedPage(BaseModel):
    url: str
    final_url: str
    status: int
    content_type: str = "text/html"
    raw_html: str
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    fetch_method: Literal["httpx", "playwright", "cache"] = "httpx"
    fetch_latency_ms: float = 0.0
    content_hash: str = ""


class ValidatedPage(BaseModel):
    url: str
    final_url: str
    domain: str
    publisher: str = ""
    title: str = ""
    main_content: str
    content_type: Literal["guideline", "news", "article", "wiki", "drug_label", "blog"] = "article"
    source_credibility: float = 0.0
    relevance_score: float = 0.0
    published_at: Optional[datetime] = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    fetch_method: str = "httpx"
    fetch_latency_ms: float = 0.0
    pii_redactions: int = 0


class EvidenceCard(BaseModel):
    claim: str = Field(..., max_length=280)
    supporting_quote: str = Field(..., max_length=200)
    confidence: float = Field(..., ge=0.0, le=1.0)
    content_type: Literal["guideline", "news", "article", "wiki", "drug_label", "blog"]


class StoredEvidenceCard(BaseModel):
    card_id: str
    sub_query: str = ""
    claim: str
    supporting_quote: str
    source_url: str
    source_domain: str
    source_publisher: str = ""
    source_title: str = ""
    source_credibility: float = 0.0
    content_type: str = "article"
    published_at: Optional[datetime] = None
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    confidence: float = 0.5
    corroborated: bool = False
    corroborated_with: List[str] = Field(default_factory=list)
    card_embedding: Optional[List[float]] = None
    extraction_meta: Dict[str, Any] = Field(default_factory=dict)


class RejectedURL(BaseModel):
    url: str
    reason: str
    layer: str


class FetchSummary(BaseModel):
    urls_attempted: int = 0
    urls_validated: int = 0
    urls_rejected: List[RejectedURL] = Field(default_factory=list)
    cache_hits: int = 0
    timed_out: bool = False  # the time budget ran out; results are partial


class WebEvidenceResult(BaseModel):
    cards: List[StoredEvidenceCard] = Field(default_factory=list)
    fetch_summary: FetchSummary = Field(default_factory=FetchSummary)
    sub_queries: List[str] = Field(default_factory=list)
