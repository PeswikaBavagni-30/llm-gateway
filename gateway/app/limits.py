"""Per-tenant rate limits (token bucket) and monthly $ budgets.

Redis backend: one Lua script checks request-bucket, token-bucket and budget
atomically in a single round-trip (keeps the hot path under ~1 ms).
Memory backend: identical semantics for local dev and tests.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class LimitResult:
    ok: bool
    reason: str = ""          # "rpm" | "tpm" | "budget"
    retry_after_s: float = 0.0
    spent_usd: float = 0.0


def _month() -> str:
    return time.strftime("%Y%m", time.gmtime())


class MemoryLimiter:
    def __init__(self) -> None:
        self.buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)
        self.spend: dict[str, float] = {}

    def _take(self, key: str, capacity: float, cost: float, now: float) -> tuple[bool, float]:
        tokens, last = self.buckets.get(key, (capacity, now))
        tokens = min(capacity, tokens + (now - last) * capacity / 60.0)
        if tokens < cost:
            self.buckets[key] = (tokens, now)
            return False, (cost - tokens) * 60.0 / capacity
        self.buckets[key] = (tokens - cost, now)
        return True, 0.0

    async def check(self, tenant: str, rpm: int, tpm: int, budget_usd: float, est_tokens: int) -> LimitResult:
        spent = self.spend.get(f"{tenant}:{_month()}", 0.0)
        if budget_usd > 0 and spent >= budget_usd:
            return LimitResult(False, "budget", 0, spent)
        now = time.monotonic()
        ok, wait = self._take(f"r:{tenant}", rpm, 1, now)
        if not ok:
            return LimitResult(False, "rpm", wait, spent)
        ok, wait = self._take(f"t:{tenant}", tpm, min(est_tokens, tpm), now)
        if not ok:
            return LimitResult(False, "tpm", wait, spent)
        return LimitResult(True, spent_usd=spent)

    async def add_spend(self, tenant: str, usd: float) -> None:
        k = f"{tenant}:{_month()}"
        self.spend[k] = self.spend.get(k, 0.0) + usd

    async def get_spend(self, tenant: str) -> float:
        return self.spend.get(f"{tenant}:{_month()}", 0.0)


_LUA = """
local function take(key, cap, cost, now)
  local b = redis.call('HMGET', key, 't', 'ts')
  local t = tonumber(b[1]) or cap
  local ts = tonumber(b[2]) or now
  t = math.min(cap, t + (now - ts) * cap / 60.0)
  local ok = t >= cost
  if ok then t = t - cost end
  redis.call('HSET', key, 't', t, 'ts', now)
  redis.call('EXPIRE', key, 120)
  if ok then return 0 end
  return (cost - t) * 60.0 / cap
end
local spent = tonumber(redis.call('GET', KEYS[3]) or '0') / 1e6
local budget = tonumber(ARGV[4])
if budget > 0 and spent >= budget then return {'budget', '0', tostring(spent)} end
local now = tonumber(ARGV[1])
local w = take(KEYS[1], tonumber(ARGV[2]), 1, now)
if w > 0 then return {'rpm', tostring(w), tostring(spent)} end
w = take(KEYS[2], tonumber(ARGV[3]), math.min(tonumber(ARGV[5]), tonumber(ARGV[3])), now)
if w > 0 then return {'tpm', tostring(w), tostring(spent)} end
return {'ok', '0', tostring(spent)}
"""


class RedisLimiter:
    def __init__(self, redis) -> None:
        self.r = redis
        self.script = redis.register_script(_LUA)

    async def check(self, tenant, rpm, tpm, budget_usd, est_tokens) -> LimitResult:
        res = await self.script(
            keys=[f"rl:r:{tenant}", f"rl:t:{tenant}", f"spend:{tenant}:{_month()}"],
            args=[time.time(), rpm, tpm, budget_usd, est_tokens])
        reason, wait, spent = (x.decode() if isinstance(x, bytes) else x for x in res)
        return LimitResult(reason == "ok", "" if reason == "ok" else reason, float(wait), float(spent))

    async def add_spend(self, tenant: str, usd: float) -> None:
        # stored as integer micro-dollars: INCRBY is atomic and exact
        key = f"spend:{tenant}:{_month()}"
        await self.r.incrby(key, int(round(usd * 1e6)))
        await self.r.expire(key, 40 * 86400)

    async def get_spend(self, tenant: str) -> float:
        v = await self.r.get(f"spend:{tenant}:{_month()}")
        return int(v or 0) / 1e6
