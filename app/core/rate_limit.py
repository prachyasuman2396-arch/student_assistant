"""Redis-backed rate limiting, login throttling and daily budgets.

Counters live only in Redis, so limits hold across processes and replicas. If Redis
is unavailable the protected endpoints fail closed (503) rather than run unlimited.
The store is a FastAPI dependency (``get_counter_store``) so tests inject an
in-memory implementation.
"""
from __future__ import annotations

from typing import Optional, Protocol, Union

from fastapi import Depends, HTTPException, Request, status

from app.core.config import settings
from app.core.logging import logger
from app.core.security import decode_access_token


class CounterStore(Protocol):
    async def incr(self, key: str, amount: int, ttl_seconds: int) -> int:
        """Atomically add ``amount`` and return the new value; set TTL on creation."""

    async def get(self, key: str) -> int: ...

    async def delete(self, key: str) -> None: ...

    async def ttl(self, key: str) -> int: ...


class CounterStoreUnavailable(RuntimeError):
    pass


class RedisCounterStore:
    def __init__(self, url: str) -> None:
        import redis.asyncio as redis

        self._redis = redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)

    async def incr(self, key: str, amount: int, ttl_seconds: int) -> int:
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incrby(key, amount)
                pipe.expire(key, ttl_seconds, nx=True)
                value, _ = await pipe.execute()
            return int(value)
        except Exception as exc:  # redis.exceptions.* and OSError
            raise CounterStoreUnavailable(str(exc)) from exc

    async def get(self, key: str) -> int:
        try:
            value = await self._redis.get(key)
        except Exception as exc:
            raise CounterStoreUnavailable(str(exc)) from exc
        return int(value or 0)

    async def delete(self, key: str) -> None:
        try:
            await self._redis.delete(key)
        except Exception as exc:
            raise CounterStoreUnavailable(str(exc)) from exc

    async def ttl(self, key: str) -> int:
        try:
            return int(await self._redis.ttl(key))
        except Exception as exc:
            raise CounterStoreUnavailable(str(exc)) from exc


_store: Optional[RedisCounterStore] = None


def get_counter_store() -> CounterStore:
    global _store
    if _store is None:
        _store = RedisCounterStore(settings.REDIS_URL)
    return _store


def client_ip(request: Request) -> str:
    if settings.TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def token_subject(request: Request) -> Optional[str]:
    """User id from a valid bearer token, without a DB lookup (auth is enforced elsewhere)."""
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        return None
    payload = decode_access_token(header[7:].strip())
    return str(payload["sub"]) if payload and payload.get("sub") else None


def _unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Service temporarily unavailable. Please try again shortly.",
    )


def _too_many(retry_after: int) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail="Too many requests. Please slow down and try again shortly.",
        headers={"Retry-After": str(max(retry_after, 1))},
    )


async def check_limit(store: CounterStore, key: str, limit: int, window_seconds: int) -> None:
    """Fixed-window counter. Raises 429 past ``limit``, 503 if the store is down."""
    try:
        count = await store.incr(key, 1, window_seconds)
        if count > limit:
            raise _too_many(await store.ttl(key))
    except CounterStoreUnavailable as exc:
        logger.error(f"Rate limit store unavailable for {key.split(':')[1]}: {exc}")
        raise _unavailable() from exc


Limit = Union[int, str]  # a number, or the name of a Settings attribute read per request


def _resolve(limit: Optional[Limit]) -> Optional[int]:
    if limit is None or isinstance(limit, int):
        return limit
    return int(getattr(settings, limit))


class RateLimit:
    """Dependency, e.g. ``Depends(RateLimit("chat", per_user="RATE_LIMIT_CHAT_PER_MINUTE_USER"))``.

    Limits given as setting names are read on every request, so configuration changes
    (and tests) take effect without re-importing routers.
    """

    def __init__(
        self,
        scope: str,
        *,
        per_user: Optional[Limit] = None,
        per_ip: Optional[Limit] = None,
        window_seconds: int = 60,
    ) -> None:
        self.scope = scope
        self.per_user = per_user
        self.per_ip = per_ip
        self.window = window_seconds

    async def __call__(self, request: Request, store: CounterStore = Depends(get_counter_store)) -> None:
        per_ip = _resolve(self.per_ip)
        if per_ip is not None:
            await check_limit(store, f"rl:{self.scope}:ip:{client_ip(request)}", per_ip, self.window)
        per_user = _resolve(self.per_user)
        if per_user is not None:
            subject = token_subject(request)
            if subject:
                await check_limit(store, f"rl:{self.scope}:user:{subject}", per_user, self.window)


# --- Login throttling ---------------------------------------------------------

def _login_key(email: str) -> str:
    return f"login:fail:{email.strip().lower()}"


async def ensure_login_not_locked(store: CounterStore, email: str) -> None:
    try:
        failures = await store.get(_login_key(email))
        if failures >= settings.LOGIN_MAX_FAILURES:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed sign-in attempts. Please wait and try again.",
                headers={"Retry-After": str(max(await store.ttl(_login_key(email)), 1))},
            )
    except CounterStoreUnavailable as exc:
        raise _unavailable() from exc


async def record_login_failure(store: CounterStore, email: str) -> None:
    try:
        await store.incr(_login_key(email), 1, settings.LOGIN_LOCKOUT_MINUTES * 60)
    except CounterStoreUnavailable as exc:
        raise _unavailable() from exc


async def clear_login_failures(store: CounterStore, email: str) -> None:
    try:
        await store.delete(_login_key(email))
    except CounterStoreUnavailable as exc:
        raise _unavailable() from exc


# --- Daily per-user token budget -------------------------------------------------

def _daily_tokens_key(user_key: str) -> str:
    from datetime import datetime, timezone

    return f"budget:tokens:{user_key}:{datetime.now(timezone.utc):%Y-%m-%d}"


async def ensure_daily_budget_left(store: CounterStore, user_key: str) -> None:
    try:
        used = await store.get(_daily_tokens_key(user_key))
    except CounterStoreUnavailable as exc:
        raise _unavailable() from exc
    if used >= settings.USER_DAILY_TOKEN_BUDGET:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="You've reached today's usage limit. It resets at midnight UTC.",
        )


async def charge_daily_tokens(store: CounterStore, user_key: str, tokens: int) -> None:
    if tokens <= 0:
        return
    try:
        await store.incr(_daily_tokens_key(user_key), tokens, 2 * 86400)
    except CounterStoreUnavailable as exc:
        logger.error(f"Could not record token usage for a user: {exc}")
