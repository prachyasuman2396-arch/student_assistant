import inspect
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import httpx
import yaml

from app.core.logging import logger
from app.research.web.observability import log_security_event

_ALLOWLISTS_PATH = os.path.join(os.path.dirname(__file__), "allowlists.yaml")


def load_allowlists() -> Dict[str, Any]:
    with open(_ALLOWLISTS_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _domain_matches(host: str, candidate: str) -> bool:
    h = host.lower().lstrip("www.")
    c = candidate.lower().lstrip("www.")
    return h == c or h.endswith("." + c)


class CredibilityScorer:
    """
    Computes source credibility score (0..10) using curated allowlists.yaml,
    TLD rules (.gov, .edu), HONcode list, UGC/commerce penalties,
    misinformation blocklist, hard denylist, and cached WHOIS/RDAP domain age.
    """

    def __init__(self, rdap_lookup=None):
        self.lists = load_allowlists()
        self._rdap_cache: Dict[str, Tuple[Optional[float], float]] = {}
        self._rdap_lookup = rdap_lookup

    async def get_domain_age_years(self, domain: str) -> Optional[float]:
        cached = self._rdap_cache.get(domain)
        if cached and cached[1] > time.time():
            return cached[0]

        age_years: Optional[float] = None
        if self._rdap_lookup is not None:
            res = self._rdap_lookup(domain)
            age_years = await res if inspect.isawaitable(res) else res
        else:
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    res = await client.get(f"https://rdap.org/domain/{domain}")
                    if res.status_code == 200:
                        data = res.json()
                        for ev in data.get("events", []):
                            if ev.get("eventAction") == "registration" and ev.get("eventDate"):
                                reg_dt = datetime.fromisoformat(ev["eventDate"].replace("Z", "+00:00"))
                                age_years = (datetime.now(timezone.utc) - reg_dt).total_seconds() / (365.25 * 86400.0)
                                break
            except Exception:
                age_years = None

        self._rdap_cache[domain] = (age_years, time.time() + 30 * 86400)
        return age_years

    def score_sync(
        self,
        url: str,
        domain_age_years: Optional[float] = None,
        user_id: str = "",
    ) -> Tuple[float, str, Optional[str]]:
        """
        Returns (score, publisher_name, rejection_reason_or_None).
        """
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        publisher = host

        # Hard denylist -> -inf
        for bad in self.lists.get("hard_denylist", []):
            if _domain_matches(host, bad):
                log_security_event("denylist_hit", url, user_id, f"Hard denylist domain: {host}")
                return float("-inf"), publisher, f"Domain '{host}' is on hard denylist."

        # Misinformation blocklist -> hard reject (-5)
        for misinfo in self.lists.get("misinformation_blocklist", []):
            if _domain_matches(host, misinfo):
                log_security_event("denylist_hit", url, user_id, f"Misinformation blocklist: {host}")
                return 0.0, publisher, f"Domain '{host}' is on medical misinformation blocklist."

        score = 0.0
        # +3 if TLD in {.gov, .edu}
        if host.endswith(".gov") or host.endswith(".edu") or ".gov." in host or ".edu." in host:
            score += 3.0

        # +3 if HONcode-certified
        for entry in self.lists.get("honcode_domains", []):
            dom = entry["domain"] if isinstance(entry, dict) else entry
            if _domain_matches(host, dom):
                score += 3.0
                break

        # +2 if publisher whitelist
        for entry in self.lists.get("publisher_whitelist", []):
            dom = entry["domain"] if isinstance(entry, dict) else entry
            if _domain_matches(host, dom):
                score += 2.0
                if isinstance(entry, dict) and entry.get("publisher"):
                    publisher = entry["publisher"]
                break

        # +1 if domain age > 2 years
        if domain_age_years is not None and domain_age_years > 2.0:
            score += 1.0

        # +1 if HTTPS
        if parsed.scheme.lower() == "https":
            score += 1.0

        # -2 if UGC
        for ugc in self.lists.get("ugc_domains", []):
            if _domain_matches(host, ugc):
                score -= 2.0
                break

        # -3 if commerce-only
        for com in self.lists.get("commerce_domains", []):
            if _domain_matches(host, com):
                score -= 3.0
                break

        clamped = max(0.0, min(10.0, score))
        return round(clamped, 2), publisher, None

    async def score(self, url: str, user_id: str = "") -> Tuple[float, str, Optional[str]]:
        host = (urlparse(url).hostname or "").lower()
        age = await self.get_domain_age_years(host) if host else None
        return self.score_sync(url, domain_age_years=age, user_id=user_id)
