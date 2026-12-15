"""Test doubles injected through dependencies (never imported by app code)."""
import time


class InMemoryCounterStore:
    """Implements app.core.rate_limit.CounterStore in memory."""

    def __init__(self):
        self.values = {}
        self.expiry = {}

    def _purge(self, key):
        if key in self.expiry and self.expiry[key] <= time.monotonic():
            self.values.pop(key, None)
            self.expiry.pop(key, None)

    async def incr(self, key, amount, ttl_seconds):
        self._purge(key)
        self.values[key] = self.values.get(key, 0) + amount
        self.expiry.setdefault(key, time.monotonic() + ttl_seconds)
        return self.values[key]

    async def get(self, key):
        self._purge(key)
        return self.values.get(key, 0)

    async def delete(self, key):
        self.values.pop(key, None)
        self.expiry.pop(key, None)

    async def ttl(self, key):
        self._purge(key)
        if key not in self.expiry:
            return -2
        return int(self.expiry[key] - time.monotonic())


class DownCounterStore:
    """A store whose backend is unreachable."""

    async def _fail(self, *args, **kwargs):
        from app.core.rate_limit import CounterStoreUnavailable

        raise CounterStoreUnavailable("connection refused")

    incr = get = delete = ttl = _fail
