"""At-most-once side effects for retried work.

The orchestrator gives every task an idempotency key (conversation:turn:task). A worker
calls ``claim`` before a side effect (saving cards, counting a cap); only the first claim
for a key returns True, across retries and across processes (the shared counter store).
"""
from typing import Optional

from app.core.rate_limit import CounterStore, get_counter_store

IDEMPOTENCY_TTL_SECONDS = 2 * 86400


async def claim(key: Optional[str], action: str, store: Optional[CounterStore] = None) -> bool:
    if not key:
        return True  # no key (direct calls, tests): nothing to deduplicate against
    store = store or get_counter_store()
    return await store.incr(f"idem:{action}:{key}", 1, IDEMPOTENCY_TTL_SECONDS) == 1
