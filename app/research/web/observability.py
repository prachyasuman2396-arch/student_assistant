from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List
from app.core.logging import logger


class WebMetricsRegistry:
    def __init__(self):
        self.web_worker_invocations_total: Dict[str, int] = defaultdict(int)
        self.web_fetch_duration_seconds: Dict[str, List[float]] = defaultdict(list)
        self.web_fetch_rejections_total: Dict[str, int] = defaultdict(int)
        self.web_compression_tokens_total: Dict[str, int] = defaultdict(int)
        self.web_corroborated_count: int = 0
        self.web_total_cards: int = 0
        self.web_cache_hits: int = 0
        self.web_cache_lookups: int = 0

    @property
    def web_corroboration_rate(self) -> float:
        return round(self.web_corroborated_count / self.web_total_cards, 4) if self.web_total_cards else 0.0

    @property
    def web_cache_hit_rate(self) -> float:
        return round(self.web_cache_hits / self.web_cache_lookups, 4) if self.web_cache_lookups else 0.0

    def snapshot(self) -> Dict[str, Any]:
        return {
            "web_worker_invocations_total": dict(self.web_worker_invocations_total),
            "web_fetch_rejections_total": dict(self.web_fetch_rejections_total),
            "web_compression_tokens_total": dict(self.web_compression_tokens_total),
            "web_corroboration_rate": self.web_corroboration_rate,
            "web_cache_hit_rate": self.web_cache_hit_rate,
        }


WEB_METRICS = WebMetricsRegistry()
WEB_SECURITY_EVENTS: List[Dict[str, Any]] = []


def log_security_event(event_type: str, url: str, user_id: str, details: str = "") -> Dict[str, Any]:
    """
    Separate structured security event stream for SSRF blocks, prompt-injection blocks,
    denylist hits, and PII-heavy rejections.
    """
    entry = {
        "event_type": event_type,
        "url": url,
        "user_id": user_id,
        "details": details,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    WEB_SECURITY_EVENTS.append(entry)
    if len(WEB_SECURITY_EVENTS) > 1000:
        del WEB_SECURITY_EVENTS[:200]
    logger.warning(f"[WEB_SECURITY] {event_type} user={user_id} url={url} details={details}")
    return entry
