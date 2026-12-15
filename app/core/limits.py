"""Server-side ceilings for every size an LLM plan, tool call or client can choose."""
from typing import Any, List, Optional

from app.core.config import settings


def clamp_int(value: Any, default: int, maximum: int, minimum: int = 1) -> int:
    """Coerce ``value`` to an int within [minimum, maximum]; ``default`` if unusable."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = default
    return max(minimum, min(n, maximum))


def mcq_count(value: Any, default: int = 5) -> int:
    return clamp_int(value, default, settings.MAX_MCQ_COUNT)


def flashcard_count(value: Any, default: int = 5) -> int:
    return clamp_int(value, default, settings.MAX_FLASHCARD_COUNT)


def retrieval_top_k(value: Any, default: int = 5) -> int:
    return clamp_int(value, default, settings.MAX_RETRIEVAL_TOP_K)


def research_results(value: Any, default: int = 5) -> int:
    return clamp_int(value, default, settings.MAX_RESEARCH_RESULTS)


def web_sub_queries(values: Optional[List[Any]]) -> Optional[List[str]]:
    if not values:
        return None
    cleaned = [str(v)[:300] for v in values if str(v).strip()]
    return cleaned[: settings.MAX_WEB_SUB_QUERIES] or None
