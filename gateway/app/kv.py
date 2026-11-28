"""Tiny shared key-value layer (Redis when configured, else in-process).

Quality scores, cache-safety stats and workflow state must be shared across
gateway workers/pods, so they live here instead of in Python globals.
"""
from __future__ import annotations

import time


class MemoryKV:
    def __init__(self) -> None:
        self.h: dict[str, dict[str, str]] = {}
        self.z: dict[str, dict[str, float]] = {}
        self.exp: dict[str, float] = {}

    def _alive(self, key: str) -> bool:
        if key in self.exp and time.time() > self.exp[key]:
            self.h.pop(key, None)
            self.exp.pop(key, None)
            return False
        return True

    async def hincr(self, key: str, field: str, amount: float = 1.0) -> float:
        self._alive(key)
        d = self.h.setdefault(key, {})
        v = float(d.get(field, 0)) + amount
        d[field] = repr(v)
        return v

    async def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.h.get(key, {})) if self._alive(key) else {}

    async def hset(self, key: str, mapping: dict) -> None:
        self._alive(key)
        self.h.setdefault(key, {}).update({k: str(v) for k, v in mapping.items()})

    async def delete(self, *keys: str) -> None:
        for k in keys:
            self.h.pop(k, None)
            self.z.pop(k, None)

    async def expire(self, key: str, seconds: int) -> None:
        self.exp[key] = time.time() + seconds

    async def zadd(self, key: str, member: str, score: float) -> None:
        self.z.setdefault(key, {})[member] = score

    async def zrevrange(self, key: str, n: int) -> list[str]:
        z = self.z.get(key, {})
        return [m for m, _ in sorted(z.items(), key=lambda kv: -kv[1])[:n]]

    async def keys(self, prefix: str) -> list[str]:
        return [k for k in list(self.h) if k.startswith(prefix) and self._alive(k)]


class RedisKV:
    def __init__(self, redis) -> None:
        self.r = redis

    @staticmethod
    def _d(x):
        return x.decode() if isinstance(x, bytes) else x

    async def hincr(self, key, field, amount=1.0):
        return float(await self.r.hincrbyfloat(key, field, amount))

    async def hgetall(self, key):
        return {self._d(k): self._d(v) for k, v in (await self.r.hgetall(key)).items()}

    async def hset(self, key, mapping):
        await self.r.hset(key, mapping={k: str(v) for k, v in mapping.items()})

    async def delete(self, *keys):
        if keys:
            await self.r.delete(*keys)

    async def expire(self, key, seconds):
        await self.r.expire(key, seconds)

    async def zadd(self, key, member, score):
        await self.r.zadd(key, {member: score})

    async def zrevrange(self, key, n):
        return [self._d(m) for m in await self.r.zrevrange(key, 0, n - 1)]

    async def keys(self, prefix):
        out = []
        async for k in self.r.scan_iter(match=prefix + "*", count=500):
            out.append(self._d(k))
        return out
