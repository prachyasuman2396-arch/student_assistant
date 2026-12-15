"""Which failures are safe to retry.

Only transient upstream conditions: timeouts, connection failures, 429 and 5xx. Anything
else (4xx, validation errors, budget or policy refusals, bugs) fails immediately: retrying
would cost money and time and give the same answer.
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional

import httpx

_TRANSIENT_NAME_HINTS = ("Timeout", "APIConnectionError", "ServiceUnavailable", "RateLimit")


def _status_of(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "code", "status"):
        value: Any = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, asyncio.CancelledError):
        return False
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    status = _status_of(exc)
    if status is not None:
        return status == 429 or 500 <= status <= 599
    return any(hint in type(exc).__name__ for hint in _TRANSIENT_NAME_HINTS)
