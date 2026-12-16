import re
from datetime import datetime, timezone
from typing import Optional, Tuple
from urllib.parse import urlparse

from charset_normalizer import from_bytes

from app.core.config import settings
from app.core.observability import traceable
from app.documents.embedder import BgeM3Embedder
from app.rag.models import get_embedder
from app.memory.consolidation.jobs import cosine_similarity
from app.research.web.credibility import CredibilityScorer
from app.research.web.extractor import extract_main_content
from app.research.web.observability import WEB_METRICS, log_security_event
from app.research.web.sanitizer import sanitize_web_text, strip_html_hidden_and_blobs
from app.research.web.schemas import FetchedPage, ValidatedPage

_PII_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN
    re.compile(r"\bMRN[-:\s]*\d{5,10}\b", re.IGNORECASE),  # Medical Record Number
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),  # Email
    re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),  # Phone
]


def _parses_as_html(html: str) -> bool:
    """True if a tolerant (browser-like) parse finds an element tree with a body."""
    if not html or "<" not in html:
        return False
    try:
        import lxml.html

        doc = lxml.html.document_fromstring(html)
    except Exception:  # lxml raises on empty/whitespace-only or binary input
        return False
    body = doc.find("body")
    return body is not None and (len(body) > 0 or bool((body.text or "").strip()))


class ValidationRejectedError(ValueError):
    def __init__(self, layer: str, reason: str):
        self.layer = layer
        self.reason = reason
        super().__init__(f"[{layer}] {reason}")


def _extract_title(html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    return re.sub(r"\s+", " ", m.group(1)).strip()[:200] if m else ""


def _infer_content_type(url: str, title: str) -> str:
    low = f"{url} {title}".lower()
    if "guideline" in low or "ada.org" in low or "who.int" in low:
        return "guideline"
    if "dailymed" in low or "label" in low or "fda.gov/drugs" in low:
        return "drug_label"
    if "news" in low or "press-release" in low:
        return "news"
    if "wikipedia.org" in low or "wiki" in low:
        return "wiki"
    return "article"


def extract_published_date(html: str, url: str) -> Optional[datetime]:
    # 1. JSON-LD datePublished
    for m in re.finditer(r'"datePublished"\s*:\s*"([^"]+)"', html):
        try:
            dt = datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    # 2. meta[property=article:published_time] or article:published
    m_meta = re.search(
        r'<meta[^>]+property=["\']article:published(?:_time)?["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    if m_meta:
        try:
            dt = datetime.fromisoformat(m_meta.group(1).replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    # 3. <time datetime="...">
    m_time = re.search(r'<time[^>]+datetime=["\']([^"\']+)["\']', html, re.IGNORECASE)
    if m_time:
        try:
            dt = datetime.fromisoformat(m_time.group(1).replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    # 4. URL pattern YYYY/MM/DD
    m_url = re.search(r"/(20\d{2})/(\d{2})/(\d{2})/", url)
    if m_url:
        try:
            return datetime(int(m_url.group(1)), int(m_url.group(2)), int(m_url.group(3)), tzinfo=timezone.utc)
        except ValueError:
            pass

    return None


def scrub_pii(text: str) -> Tuple[str, int]:
    hits = 0
    cleaned = text
    for pat in _PII_PATTERNS:
        cleaned, n = pat.subn("[REDACTED_PII]", cleaned)
        hits += n
    return cleaned, hits


class WebValidator:
    """
    7-Layer Web Content Validation Pipeline:
      a. Syntactic (tolerant HTML5 parse after charset normalization)
      b. Extraction (trafilatura main content, >= 1KB, else rejected as thin)
      c. Credibility (allowlists, blocklists, score >= 3.0)
      d. Relevance (bge-m3 cosine >= 0.55)
      e. Freshness (reject news/guidelines > 18 months old)
      f. Sanitization (reuse app/prompts/sanitizer.py + strip hidden/base64)
      g. PII/PHI scrub (reject if > 3 PII hits)
    """

    def __init__(
        self,
        credibility_scorer: Optional[CredibilityScorer] = None,
        embedder: Optional[BgeM3Embedder] = None,
    ):
        self.credibility = credibility_scorer or CredibilityScorer()
        self.embedder = embedder or get_embedder()

    @traceable(name="web:validate", run_type="chain")
    async def validate(
        self,
        page: FetchedPage,
        query: str,
        user_id: str,
        now: Optional[datetime] = None,
    ) -> ValidatedPage:
        ref_now = now or datetime.now(timezone.utc)
        raw_html = page.raw_html or ""

        # Normalize charset on bytes
        best = from_bytes(raw_html.encode("utf-8", errors="replace")).best()
        normalized_html = str(best) if best else raw_html

        # Strip hidden elements / comments / zero-width chars before parsing
        clean_html = strip_html_hidden_and_blobs(normalized_html)

        # (a) SYNTACTIC: tolerant parse, as browsers do. A strict parser (lxml recover=False)
        # rejected HTML5 sectioning elements (<main>, <article>, <nav>, ...) and so nearly
        # every real page. Only input that is not an HTML document at all is rejected here.
        if not _parses_as_html(clean_html):
            WEB_METRICS.web_fetch_rejections_total["syntactic"] += 1
            raise ValidationRejectedError("syntactic", "Not an HTML document (no parseable elements).")

        # (b) EXTRACTION: parseability is judged by what can be extracted.
        main_content = extract_main_content(clean_html)
        if not main_content or len(main_content.encode("utf-8")) < 1024:
            WEB_METRICS.web_fetch_rejections_total["extraction"] += 1
            raise ValidationRejectedError(
                "extraction",
                "Extracted main content is empty or < 1KB (error page, app shell or thin page).",
            )

        # (c) CREDIBILITY
        cred_score, publisher, block_reason = await self.credibility.score(page.final_url, user_id=user_id)
        if block_reason is not None:
            WEB_METRICS.web_fetch_rejections_total["credibility"] += 1
            raise ValidationRejectedError("credibility", block_reason)
        if cred_score < settings.WEB_WORKER_CREDIBILITY_FLOOR:
            WEB_METRICS.web_fetch_rejections_total["credibility"] += 1
            raise ValidationRejectedError(
                "credibility",
                f"Credibility score {cred_score} below floor {settings.WEB_WORKER_CREDIBILITY_FLOOR}.",
            )

        # (f) SANITIZATION (run before embedding/PII so injected text is caught early)
        sanitized_content, critical_inj = sanitize_web_text(main_content)
        if critical_inj:
            WEB_METRICS.web_fetch_rejections_total["sanitization"] += 1
            log_security_event("injection_blocked", page.final_url, user_id, "Prompt injection detected in web page")
            raise ValidationRejectedError("sanitization", "Critical prompt-injection pattern detected.")

        # (d) RELEVANCE
        q_vec, c_vec = await self.embedder.aembed_texts([query, sanitized_content[:3000]])
        rel_score = cosine_similarity(q_vec, c_vec)
        if rel_score < settings.WEB_WORKER_RELEVANCE_FLOOR:
            WEB_METRICS.web_fetch_rejections_total["relevance"] += 1
            raise ValidationRejectedError(
                "relevance",
                f"Relevance cosine {rel_score:.3f} below floor {settings.WEB_WORKER_RELEVANCE_FLOOR}.",
            )

        # (e) FRESHNESS
        title = _extract_title(clean_html)
        content_type = _infer_content_type(page.final_url, title)
        published_at = extract_published_date(clean_html, page.final_url)
        if published_at is not None and content_type in ("news", "guideline"):
            age_days = (ref_now - published_at).total_seconds() / 86400.0
            if age_days > settings.WEB_WORKER_FRESHNESS_STALE_DAYS:
                WEB_METRICS.web_fetch_rejections_total["freshness"] += 1
                raise ValidationRejectedError(
                    "freshness",
                    f"Page is {int(age_days)} days old (> {settings.WEB_WORKER_FRESHNESS_STALE_DAYS}d limit for {content_type}).",
                )

        # (g) PII / PHI SCRUB
        scrubbed_content, pii_hits = scrub_pii(sanitized_content)
        if pii_hits > 3:
            WEB_METRICS.web_fetch_rejections_total["pii_scrub"] += 1
            log_security_event("pii_heavy_rejected", page.final_url, user_id, f"{pii_hits} PII hits")
            raise ValidationRejectedError("pii_scrub", f"Too many PII/PHI hits ({pii_hits} > 3).")

        domain = (urlparse(page.final_url).hostname or "").lower()
        return ValidatedPage(
            url=page.url,
            final_url=page.final_url,
            domain=domain,
            publisher=publisher,
            title=title or domain,
            main_content=scrubbed_content,
            content_type=content_type,  # type: ignore
            source_credibility=cred_score,
            relevance_score=round(rel_score, 4),
            published_at=published_at,
            fetched_at=page.fetched_at,
            fetch_method=page.fetch_method,
            fetch_latency_ms=page.fetch_latency_ms,
            pii_redactions=pii_hits,
        )
