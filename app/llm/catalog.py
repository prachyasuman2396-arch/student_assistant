"""Startup check that the configured LLM model IDs exist at the providers (Phase 7.4).

Providers retire model IDs (e.g. Groq's llama-3.x on free tiers, Gemini 1.5). A wrong ID
otherwise surfaces as failed answers at request time. With an API key configured, the
provider's model list is fetched once at startup: in production a missing model stops startup;
elsewhere it is logged. Keys are sent in headers, never in URLs.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from app.core.config import settings
from app.core.logging import logger

ROOT = Path(__file__).resolve().parents[2]
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def configured_models() -> Dict[str, Set[str]]:
    return {
        "groq": {settings.GROQ_MODEL, settings.GROQ_FAST_MODEL},
        "gemini": {settings.GEMINI_MODEL, settings.GEMINI_FLASH_MODEL, settings.GEMINI_VISION_MODEL},
    }


async def _groq_ids(client: httpx.AsyncClient) -> Set[str]:
    r = await client.get(GROQ_MODELS_URL, headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"})
    r.raise_for_status()
    return {m["id"] for m in r.json().get("data", [])}


async def _gemini_ids(client: httpx.AsyncClient) -> Set[str]:
    ids: Set[str] = set()
    params: Dict[str, Any] = {"pageSize": 1000}
    for _ in range(20):  # pagination guard
        r = await client.get(GEMINI_MODELS_URL, params=params, headers={"x-goog-api-key": settings.GEMINI_API_KEY})
        r.raise_for_status()
        body = r.json()
        ids |= {m["name"].removeprefix("models/") for m in body.get("models", [])}
        if not body.get("nextPageToken"):
            break
        params["pageToken"] = body["nextPageToken"]
    return ids


async def verify_models(transport: Optional[httpx.AsyncBaseTransport] = None) -> Dict[str, Any]:
    wanted = configured_models()
    providers = [
        ("groq", bool(settings.GROQ_API_KEY), _groq_ids),
        ("gemini", bool(settings.ENABLE_GEMINI and settings.GEMINI_API_KEY), _gemini_ids),
    ]
    missing: List[Tuple[str, str]] = []
    skipped: List[str] = []
    unreachable: List[str] = []
    async with httpx.AsyncClient(transport=transport, timeout=10.0, trust_env=False) as client:
        for name, has_key, fetch in providers:
            if not has_key:
                skipped.append(name)
                continue
            try:
                available = await fetch(client)
            except (httpx.HTTPError, KeyError, ValueError) as e:
                logger.error(f"Could not list {name} models at startup: {e!r}")
                unreachable.append(name)
                continue
            missing += [(name, m) for m in sorted(wanted[name]) if m not in available]
    return {"missing": missing, "skipped": skipped, "unreachable": unreachable}


async def check_models_at_startup(transport: Optional[httpx.AsyncBaseTransport] = None) -> Dict[str, Any]:
    report = await verify_models(transport)
    if report["missing"]:
        names = ", ".join(f"{p}:{m}" for p, m in report["missing"])
        message = f"Configured LLM models not offered by the provider: {names}. Update GROQ_*/GEMINI_* settings."
        if settings.ENVIRONMENT.strip().lower() == "production":
            raise RuntimeError(message)
        logger.error(message)
    return report
