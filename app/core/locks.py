"""A small Redis lock: SET NX with a TTL and an owner token, released only by its owner."""
import uuid
from typing import Any

# Delete the key only if it still holds our token (a lock that expired and was re-taken by
# someone else must not be released by us).
_RELEASE = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"


class RedisLock:
    def __init__(self, redis: Any, name: str, ttl_seconds: int):
        self.redis = redis
        self.key = f"lock:{name}"
        self.ttl = ttl_seconds
        self.token = uuid.uuid4().hex
        self.held = False

    async def acquire(self) -> bool:
        self.held = bool(await self.redis.set(self.key, self.token, nx=True, ex=self.ttl))
        return self.held

    async def release(self) -> None:
        await self.redis.eval(_RELEASE, 1, self.key, self.token)
        self.held = False
