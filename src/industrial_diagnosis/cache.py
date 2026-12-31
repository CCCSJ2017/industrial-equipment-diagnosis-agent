from __future__ import annotations

import json
import time
from typing import Any, Protocol


class ResponseCache(Protocol):
    def get_json(self, key: str) -> Any | None: ...
    def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None: ...
    def delete(self, key: str) -> None: ...
    def close(self) -> None: ...


class MemoryCache:
    """TTL cache used for offline tests and single-process local runs."""

    backend = "memory"

    def __init__(self, default_ttl_seconds: int = 300) -> None:
        self.default_ttl = max(1, int(default_ttl_seconds))
        self._store: dict[str, tuple[float, str]] = {}

    def get_json(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, raw = item
        if expires_at < time.time():
            self._store.pop(key, None)
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            self._store.pop(key, None)
            return None

    def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = self.default_ttl if ttl_seconds is None else max(1, int(ttl_seconds))
        self._store[key] = (time.time() + ttl, json.dumps(value, ensure_ascii=False))

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def close(self) -> None:
        self._store.clear()


class RedisCache:
    """Redis JSON cache. A unavailable Redis instance is a startup/runtime error
    only when explicitly selected; local development can use MemoryCache.
    """

    backend = "redis"

    def __init__(self, url: str, default_ttl_seconds: int = 300) -> None:
        import redis

        self.url = url
        self.default_ttl = max(1, int(default_ttl_seconds))
        self.client = redis.Redis.from_url(url, decode_responses=True)
        self.client.ping()

    def get_json(self, key: str) -> Any | None:
        raw = self.client.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return None

    def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = self.default_ttl if ttl_seconds is None else max(1, int(ttl_seconds))
        self.client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)

    def delete(self, key: str) -> None:
        self.client.delete(key)

    def close(self) -> None:
        self.client.close()


def build_cache(redis_url: str = "", default_ttl_seconds: int = 300) -> ResponseCache:
    if redis_url:
        return RedisCache(redis_url, default_ttl_seconds)
    return MemoryCache(default_ttl_seconds)
