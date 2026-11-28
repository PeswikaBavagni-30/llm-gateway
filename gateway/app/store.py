"""Tenants, API keys and the request/usage log (memory or Postgres)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field


def hash_key(k: str) -> str:
    return hashlib.sha256(k.encode()).hexdigest()


@dataclass
class Tenant:
    id: str
    name: str
    rpm: int = 600
    tpm: int = 200_000
    monthly_budget_usd: float = 100.0
    routing_policy: str = "balanced"  # cost | balanced | quality | latency
    pii_redaction: bool = True
    cache_enabled: bool = True
    allowed_models: list[str] = field(default_factory=list)  # empty = all
    # quality-verified routing
    shadow_rate: float = 0.05          # share of served requests re-evaluated against the reference model
    quality_floor: float = 0.80        # demote a (task, model) route whose judged quality falls below this
    # data residency
    pii_policy: str = "redact"         # redact | self_hosted | block
    allowed_regions: list[str] = field(default_factory=list)  # empty = anywhere


@dataclass
class UsageRecord:
    id: str
    ts: float
    tenant_id: str
    requested_model: str
    model: str
    provider: str
    task: str
    status: int
    cache: str              # miss | exact | semantic | off
    input_tokens: int
    output_tokens: int
    cost_usd: float
    baseline_cost_usd: float  # what the same request would cost on the baseline model, no cache
    latency_ms: float
    ttft_ms: float
    overhead_ms: float        # time spent inside the gateway itself
    fallbacks: int
    pii_found: int
    stream: bool
    error: str = ""
    spans: list = field(default_factory=list)  # [(name, start_ms, dur_ms)]
    # workflow / outcome
    workflow_id: str = ""
    workflow_name: str = ""
    # data residency audit trail
    region: str = ""
    data_policy: str = ""
    allowed_regions: str = ""
    data_route: str = ""
    # cache / quality
    cache_key: str = ""
    cache_route: str = ""
    similarity: float = 0.0
    demoted_skipped: list = field(default_factory=list)
    shadow: bool = False


def record_from(d: dict) -> UsageRecord:
    known = UsageRecord.__dataclass_fields__
    return UsageRecord(**{k: v for k, v in d.items() if k in known})


def tenant_from(d: dict) -> Tenant:
    known = Tenant.__dataclass_fields__
    return Tenant(**{k: v for k, v in d.items() if k in known})


def new_id() -> str:
    return uuid.uuid4().hex[:16]


class MemoryStore:
    def __init__(self) -> None:
        self.tenants: dict[str, Tenant] = {}
        self.keys: dict[str, tuple[str, str]] = {}  # key_hash -> (tenant_id, prefix)
        self.usage: deque[UsageRecord] = deque(maxlen=50_000)

    async def init(self) -> None: ...

    async def create_tenant(self, t: Tenant) -> None:
        self.tenants[t.id] = t

    async def update_tenant(self, t: Tenant) -> None:
        self.tenants[t.id] = t

    async def list_tenants(self) -> list[Tenant]:
        return list(self.tenants.values())

    async def get_tenant(self, tid: str) -> Tenant | None:
        return self.tenants.get(tid)

    async def create_key(self, tenant_id: str, raw: str | None = None) -> str:
        raw = raw or "gw-" + secrets.token_urlsafe(24)
        self.keys[hash_key(raw)] = (tenant_id, raw[:7])
        return raw

    async def tenant_for_key(self, raw: str) -> Tenant | None:
        e = self.keys.get(hash_key(raw))
        return self.tenants.get(e[0]) if e else None

    async def log(self, r: UsageRecord) -> None:
        self.usage.append(r)

    async def recent(self, since_ts: float, limit: int = 50_000) -> list[UsageRecord]:
        return [r for r in self.usage if r.ts >= since_ts][-limit:]

    async def get(self, rid: str) -> UsageRecord | None:
        return next((r for r in reversed(self.usage) if r.id == rid), None)


SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS tenants (id TEXT PRIMARY KEY, data JSONB NOT NULL);
CREATE TABLE IF NOT EXISTS api_keys (key_hash TEXT PRIMARY KEY, tenant_id TEXT REFERENCES tenants(id),
  prefix TEXT, created_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE IF NOT EXISTS usage_logs (
  id TEXT PRIMARY KEY, ts DOUBLE PRECISION NOT NULL, tenant_id TEXT NOT NULL, model TEXT, provider TEXT,
  status INT, cache TEXT, cost_usd DOUBLE PRECISION, data JSONB NOT NULL);
CREATE INDEX IF NOT EXISTS usage_ts_idx ON usage_logs (ts DESC);
CREATE INDEX IF NOT EXISTS usage_tenant_ts_idx ON usage_logs (tenant_id, ts DESC);
CREATE TABLE IF NOT EXISTS cache_entries (
  exact_key TEXT PRIMARY KEY, scope TEXT NOT NULL, prompt TEXT, embedding vector(384),
  response TEXT, model TEXT, created_at TIMESTAMPTZ DEFAULT now());
CREATE INDEX IF NOT EXISTS cache_scope_idx ON cache_entries (scope);
ALTER TABLE cache_entries ADD COLUMN IF NOT EXISTS ttl_s INT NOT NULL DEFAULT 86400;
ALTER TABLE cache_entries ADD COLUMN IF NOT EXISTS tags TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE cache_entries ADD COLUMN IF NOT EXISTS tenant TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS cache_tags_idx ON cache_entries USING gin (tags);
CREATE INDEX IF NOT EXISTS cache_hnsw_idx ON cache_entries USING hnsw (embedding vector_cosine_ops);
"""


class PostgresStore:
    def __init__(self, pool, write_pool=None) -> None:
        self.pool, self.wpool = pool, write_pool or pool
        self._key_cache: dict[str, tuple[Tenant, float]] = {}  # avoid a DB hit per request
        self._buf: list[UsageRecord] = []
        self._flusher: asyncio.Task | None = None

    async def init(self) -> None:
        async with self.pool.acquire() as c:
            await c.execute(SCHEMA)

    async def create_tenant(self, t: Tenant) -> None:
        await self.pool.execute("INSERT INTO tenants(id, data) VALUES ($1,$2) ON CONFLICT (id) DO NOTHING",
                                t.id, json.dumps(asdict(t)))

    async def update_tenant(self, t: Tenant) -> None:
        await self.pool.execute("UPDATE tenants SET data=$2 WHERE id=$1", t.id, json.dumps(asdict(t)))
        self._key_cache.clear()

    async def list_tenants(self) -> list[Tenant]:
        return [tenant_from(json.loads(r["data"])) for r in await self.pool.fetch("SELECT data FROM tenants ORDER BY id")]

    async def get_tenant(self, tid: str) -> Tenant | None:
        r = await self.pool.fetchrow("SELECT data FROM tenants WHERE id=$1", tid)
        return tenant_from(json.loads(r["data"])) if r else None

    async def create_key(self, tenant_id: str, raw: str | None = None) -> str:
        raw = raw or "gw-" + secrets.token_urlsafe(24)
        await self.pool.execute("INSERT INTO api_keys(key_hash, tenant_id, prefix) VALUES ($1,$2,$3) "
                                "ON CONFLICT DO NOTHING", hash_key(raw), tenant_id, raw[:7])
        return raw

    async def tenant_for_key(self, raw: str) -> Tenant | None:
        h = hash_key(raw)
        hit = self._key_cache.get(h)
        if hit and time.monotonic() - hit[1] < 30:
            return hit[0]
        r = await self.pool.fetchrow("SELECT t.data FROM api_keys k JOIN tenants t ON t.id=k.tenant_id "
                                     "WHERE k.key_hash=$1", h)
        if not r:
            return None
        t = tenant_from(json.loads(r["data"]))
        self._key_cache[h] = (t, time.monotonic())
        return t

    async def log(self, r: UsageRecord) -> None:
        # Buffered: a background flusher writes batches, so the hot path never waits on an INSERT.
        self._buf.append(r)
        if self._flusher is None:
            self._flusher = asyncio.create_task(self._flush_loop())

    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            await self.flush()

    async def flush(self) -> None:
        if not self._buf:
            return
        batch, self._buf = self._buf, []
        try:
            await self.wpool.executemany(
                "INSERT INTO usage_logs(id, ts, tenant_id, model, provider, status, cache, cost_usd, data) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) ON CONFLICT (id) DO NOTHING",
                [(r.id, r.ts, r.tenant_id, r.model, r.provider, r.status, r.cache, r.cost_usd,
                  json.dumps(asdict(r))) for r in batch])
        except Exception as e:  # keep the batch for the next attempt rather than dropping billing data
            print(f"[usage flush] {e!r}")
            self._buf = batch + self._buf

    async def recent(self, since_ts: float, limit: int = 50_000) -> list[UsageRecord]:
        rows = await self.pool.fetch("SELECT data FROM usage_logs WHERE ts >= $1 ORDER BY ts DESC LIMIT $2",
                                     since_ts, limit)
        recs = [record_from(json.loads(r["data"])) for r in reversed(rows)]
        return (recs + [r for r in self._buf if r.ts >= since_ts])[-limit:]

    async def get(self, rid: str) -> UsageRecord | None:
        for b in self._buf:
            if b.id == rid:
                return b
        r = await self.pool.fetchrow("SELECT data FROM usage_logs WHERE id=$1", rid)
        return record_from(json.loads(r["data"])) if r else None


# ---------------------------------------------------------------- SQL-side aggregation
# The dashboard polls this. Aggregating in Postgres (instead of loading rows into Python)
# keeps the gateway's event loop free for the data plane.
_F = lambda k, t="float8": f"(data->>'{k}')::{t}"
_OK_UP = "status=200 AND provider<>'cache'"
_GROUP_KEYS = {"by_model": "CASE WHEN provider='cache' THEN 'cache' ELSE model END",
               "by_task_model": "(data->>'task') || '|' || CASE WHEN provider='cache' THEN 'cache' ELSE model END",
               "by_tenant": "tenant_id", "by_task": "data->>'task'"}


async def pg_overview(pool, window: int) -> dict:
    since, buckets = time.time() - window, 30
    width = max(window / buckets, 1)
    async with pool.acquire() as c:
        t = await c.fetchrow(f"""
            SELECT count(*) n, count(*) FILTER (WHERE status<>200) errors,
              coalesce(sum(cost_usd) FILTER (WHERE status=200),0) cost,
              coalesce(sum({_F('baseline_cost_usd')}) FILTER (WHERE status=200),0) base,
              count(*) FILTER (WHERE status=200 AND cache IN ('exact','semantic')) hits,
              count(*) FILTER (WHERE status=200 AND cache<>'off') lookups,
              coalesce(sum({_F('fallbacks','int')}),0) fb, coalesce(sum({_F('pii_found','int')}),0) pii,
              coalesce(sum({_F('input_tokens','int')}+{_F('output_tokens','int')}) FILTER (WHERE status=200),0) tokens,
              percentile_cont(ARRAY[0.5,0.95,0.99]) WITHIN GROUP (ORDER BY {_F('overhead_ms')}) FILTER (WHERE {_OK_UP}) oh,
              percentile_cont(ARRAY[0.5,0.95,0.99]) WITHIN GROUP (ORDER BY {_F('latency_ms')}) FILTER (WHERE {_OK_UP}) lat,
              percentile_cont(ARRAY[0.5,0.95]) WITHIN GROUP (ORDER BY {_F('ttft_ms')}) FILTER (WHERE {_OK_UP}) ttft
            FROM usage_logs WHERE ts >= $1""", since)
        srows = await c.fetch(f"""
            SELECT least(floor((ts-$1)/$2)::int, {buckets - 1}) b, count(*) n,
              count(*) FILTER (WHERE status<>200) e, count(*) FILTER (WHERE cache IN ('exact','semantic')) h,
              coalesce(sum(cost_usd),0) c, coalesce(sum({_F('baseline_cost_usd')}),0) bl
            FROM usage_logs WHERE ts >= $1 GROUP BY 1""", since, width)
        groups = {}
        for name, key in _GROUP_KEYS.items():
            rows = await c.fetch(f"""
                SELECT {key} k, count(*) n, sum(cost_usd) c, sum({_F('baseline_cost_usd')}) bl,
                  sum({_F('input_tokens','int')}+{_F('output_tokens','int')}) tok,
                  percentile_cont(0.95) WITHIN GROUP (ORDER BY {_F('latency_ms')}) p95
                FROM usage_logs WHERE ts >= $1 AND status=200 GROUP BY 1 ORDER BY n DESC""", since)
            groups[name] = {r["k"]: {"requests": r["n"], "cost_usd": round(r["c"], 6), "baseline_usd": round(r["bl"], 6),
                                     "tokens": r["tok"], "p95_ms": round(r["p95"], 3)} for r in rows}
    series = [{"t": since + (i + 1) * width, "requests": 0, "errors": 0, "cache_hits": 0, "cost": 0.0, "baseline": 0.0}
              for i in range(buckets)]
    for r in srows:
        if 0 <= r["b"] < buckets:
            series[r["b"]].update(requests=r["n"], errors=r["e"], cache_hits=r["h"], cost=r["c"], baseline=r["bl"])
    q = lambda arr, i: round(arr[i], 3) if arr else 0.0
    cost, base = t["cost"], t["base"]
    return {
        "window_s": window,
        "totals": {"requests": t["n"], "errors": t["errors"], "rps": round(t["n"] / window, 3),
                   "cost_usd": round(cost, 6), "baseline_cost_usd": round(base, 6), "saved_usd": round(base - cost, 6),
                   "savings_pct": round(100 * (1 - cost / base), 2) if base else 0.0,
                   "cache_hit_rate": round(t["hits"] / t["lookups"], 4) if t["lookups"] else 0.0,
                   "fallbacks": t["fb"], "pii_redacted": t["pii"], "tokens": t["tokens"]},
        "overhead_ms": {"p50": q(t["oh"], 0), "p95": q(t["oh"], 1), "p99": q(t["oh"], 2)},
        "latency_ms": {"p50": q(t["lat"], 0), "p95": q(t["lat"], 1), "p99": q(t["lat"], 2)},
        "ttft_ms": {"p50": q(t["ttft"], 0), "p95": q(t["ttft"], 1)},
        "series": series, **groups,
    }
