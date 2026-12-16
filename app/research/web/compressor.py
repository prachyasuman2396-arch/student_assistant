import json
import re
import uuid
from typing import List, Optional
from pydantic import BaseModel, Field, ValidationError

from app.prompts.fencing import fence, with_trust_policy
from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.llm.router import LLMRouter
from app.llm.schemas import ComplexityLevel, LLMMessage, TaskType
from app.prompts.web_compression import WEB_COMPRESSION_SYSTEM_PROMPT
from app.research.web.observability import WEB_METRICS
from app.research.web.sanitizer import sanitize_web_text
from app.research.web.schemas import EvidenceCard, StoredEvidenceCard, ValidatedPage


def _normalize_for_quote(text: str) -> str:
    """Case-, whitespace- and quote-style-insensitive form for verbatim quote checks."""
    t = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"\s+", " ", t).strip()
    return t.strip(" .\"'\u2026")


class _CompressionEnvelope(BaseModel):
    cards: List[EvidenceCard] = Field(default_factory=list, max_length=3)


class WebCompressor:
    """
    Compresses validated web page content into <=3 schema-validated EvidenceCards
    via `app/llm/router.py` (no direct provider SDK calls).
    Enforces 6k input token cap, 2k output token cap, 2 retries on schema violation,
    and sanitizes all LLM-emitted claim/quote text.
    """

    def __init__(self, router: Optional[LLMRouter] = None):
        self.router = router or LLMRouter()

    @staticmethod
    def _truncate_to_tokens(text: str, max_tokens: int = 6000) -> str:
        # ~4 chars per token conservative bound
        max_chars = max_tokens * 4
        return text[:max_chars]

    @traceable(name="web:compress", run_type="llm")
    async def compress(
        self,
        page: ValidatedPage,
        query: str,
        sub_query: str = "",
        max_cards: int = settings.WEB_WORKER_MAX_CARDS_PER_SOURCE,
    ) -> List[StoredEvidenceCard]:
        truncated = self._truncate_to_tokens(page.main_content, max_tokens=6000)
        base_prompt = (
            f"Query: {query}\n"
            f"Source Domain: {page.domain} (Publisher: {page.publisher}, Type: {page.content_type})\n\n"
            "SOURCE TEXT:\n" + fence("web_page", truncated, source=page.url)
        )

        last_err: Optional[Exception] = None
        parsed_cards: Optional[List[EvidenceCard]] = None

        for attempt in range(1, 4):  # initial + max 2 retries
            sys_prompt = with_trust_policy(WEB_COMPRESSION_SYSTEM_PROMPT)
            if attempt > 1:
                sys_prompt += (
                    f"\nCRITICAL: Attempt {attempt} — your previous output failed JSON schema validation "
                    f"({last_err}). Ensure claim <= 280 chars, supporting_quote <= 200 chars, valid JSON only."
                )

            try:
                resp = await self.router.execute_with_fallback(
                    task_type=TaskType.CLASSIFICATION,
                    messages=[
                        LLMMessage(role="system", content=sys_prompt),
                        LLMMessage(role="user", content=base_prompt),
                    ],
                    complexity=ComplexityLevel.LOW,
                    temperature=0.1,
                    max_tokens=2000,
                )
                if resp.tokens_used:
                    WEB_METRICS.web_compression_tokens_total[resp.model] += int(resp.tokens_used)

                raw = re.sub(r"^```json\s*|\s*```$", "", resp.content.strip())
                data = json.loads(raw)
                if isinstance(data, list):
                    data = {"cards": data[:max_cards]}
                envelope = _CompressionEnvelope.model_validate(data)
                parsed_cards = envelope.cards[:max_cards]
                break
            except (json.JSONDecodeError, ValidationError, ValueError) as ve:
                last_err = ve
                logger.warning(f"[WebCompressor] Schema violation for {page.url} (attempt {attempt}/3): {ve}")
            except Exception as exc:
                last_err = exc
                logger.warning(f"[WebCompressor] LLM error for {page.url} (attempt {attempt}/3): {exc}")

        if not parsed_cards:
            logger.warning(f"[WebCompressor] Dropping source {page.url} after 3 failed compression attempts.")
            return []

        page_text = _normalize_for_quote(page.main_content)
        out: List[StoredEvidenceCard] = []
        for card in parsed_cards:
            clean_claim, inj_c = sanitize_web_text(card.claim)
            clean_quote, inj_q = sanitize_web_text(card.supporting_quote)
            if inj_c or inj_q or not clean_claim:
                continue
            # The quote is shown to students as verbatim source text: it must be on the page.
            if _normalize_for_quote(clean_quote) not in page_text:
                WEB_METRICS.web_fetch_rejections_total["quote_not_in_source"] += 1
                logger.warning(f"[WebCompressor] Dropped a card from {page.url}: its quote is not on the page.")
                continue
            out.append(
                StoredEvidenceCard(
                    card_id=str(uuid.uuid4()),
                    sub_query=sub_query or query,
                    claim=clean_claim[:280],
                    supporting_quote=clean_quote[:200],
                    source_url=page.final_url,
                    source_domain=page.domain,
                    source_publisher=page.publisher,
                    source_title=page.title,
                    source_credibility=page.source_credibility,
                    content_type=card.content_type,
                    published_at=page.published_at,
                    retrieved_at=page.fetched_at,
                    confidence=card.confidence,
                    corroborated=False,
                    corroborated_with=[],
                    extraction_meta={
                        "fetch_method": page.fetch_method,
                        "fetch_latency_ms": page.fetch_latency_ms,
                        "virtual_model": settings.WEB_WORKER_LLM_VIRTUAL_MODEL,
                    },
                )
            )
        return out
