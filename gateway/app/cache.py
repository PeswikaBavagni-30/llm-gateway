"""Two-level response cache: exact hash, then semantic (embedding) similarity.

Cache scope = tenant + model tier + hash(system prompt + earlier turns). Only
the final user message is embedded, so "same question, same context" hits and
"same question, different conversation" does not.

Safety features (a wrong cached answer is worse than paying for a fresh one):
  * entity guard: numbers / PII placeholders / quoted strings must match exactly
  * freshness classes: volatile topics (prices, "today", news) expire in minutes,
    evergreen how-tos last a week
  * source tags + invalidation: entries carry tags (e.g. "doc:refund-policy"); when
    that document changes the app calls POST /v1/cache/invalidate
  * feedback + judge verification remove bad entries and tighten the per-route
    threshold (see quality.CacheSafety)

Backends: in-memory numpy matrix (dev) or Postgres + pgvector (prod).
"""
from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .config import settings

DIM = 384


class HashEmbedder:
    """Zero-dependency, ~0.1 ms embedder: hashed word unigrams/bigrams + char trigrams.

    Captures lexical paraphrase ("how do I reset my password" ~ "how can I reset
    my password?"), not deep semantics. Use EMBEDDER=minilm for that.
    """

    _stop = {"the", "a", "an", "is", "are", "do", "does", "i", "my", "me", "to", "of", "can", "you",
             "please", "how", "what", "could", "would", "should", "in", "on", "for"}

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        words = re.findall(r"[a-z0-9]+", text.lower())
        content = [w for w in words if w not in self._stop] or words
        feats = [(w, 1.0) for w in content]
        feats += [(a + "_" + b, 0.7) for a, b in zip(content, content[1:])]
        joined = " ".join(content)
        feats += [(joined[i:i + 3], 0.3) for i in range(len(joined) - 2)]
        for f, w in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % DIM] += w if (h >> 63) & 1 else -w
        n = np.linalg.norm(v)
        return v / n if n else v


class MiniLMEmbedder:
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer  # optional heavy dependency
        self.m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def embed(self, text: str) -> np.ndarray:
        return self.m.encode(text, normalize_embeddings=True).astype(np.float32)


def make_embedder():
    return MiniLMEmbedder() if settings.embedder == "minilm" else HashEmbedder()


@dataclass
class CacheHit:
    response: str
    model: str
    similarity: float
    kind: str      # "exact" | "semantic"
    key: str = ""  # exact_key of the stored entry (for feedback / deletion)


def scope_key(tenant: str, tier: str, messages: list[dict]) -> str:
    ctx = "\x1e".join(f"{m['role']}:{m.get('content','')}" for m in messages[:-1])
    return hashlib.sha256(f"{tenant}|{tier}|{ctx}".encode()).hexdigest()[:32]


def _exact_key(scope: str, prompt: str) -> str:
    return hashlib.sha256(f"{scope}|{prompt.strip().lower()}".encode()).hexdigest()


# ---------------------------------------------------------------- freshness
_VOLATILE = re.compile(r"\b(today|tonight|now|current(ly)?|latest|right now|this (week|month)|price|prices|"
                       r"stock|weather|news|score|exchange rate|trending|live)\b", re.I)
_TRANSACTIONAL = re.compile(r"\b(order|status|balance|account|delivery|tracking|invoice|ticket)\b", re.I)
_EVERGREEN = re.compile(r"\b(how (do|can|to)|what is|what are|explain|define|definition|policy|guide|steps)\b", re.I)


def freshness(prompt: str) -> tuple[int, str]:
    """(ttl seconds, class). Checked most-volatile first."""
    if _VOLATILE.search(prompt):
        return 600, "volatile"
    if _TRANSACTIONAL.search(prompt):
        return 3600, "transactional"
    if _EVERGREEN.search(prompt):
        return 7 * 86400, "evergreen"
    return settings.cache_ttl_s, "standard"


_ENTITY = re.compile(r"\d+(?:[.,]\d+)*|<[A-Z]+_\d+>|\"[^\"]+\"|'[^']{2,}'")


def entities(text: str) -> frozenset:
    """Numbers, PII placeholders and quoted strings. Two prompts that differ in these
    ("order 1234" vs "order 5678") must never share a cached answer."""
    return frozenset(_ENTITY.findall(text))


# ---------------------------------------------------------------- stores
@dataclass
class Entry:
    key: str
    scope: str
    tenant: str
    prompt: str
    vec: np.ndarray
    response: str
    model: str
    ts: float
    ttl: int
    tags: tuple

    def alive(self) -> bool:
        return time.time() - self.ts < self.ttl


class MemoryVectorStore:
    def __init__(self, max_entries: int = 50_000):
        self.by_key: OrderedDict[str, Entry] = OrderedDict()
        self.by_scope: dict[str, dict[str, Entry]] = {}
        self.max_entries = max_entries

    async def search(self, key: str, scope: str, vec: np.ndarray):
        e = self.by_key.get(key)
        ex = (e.response, e.model) if e and e.alive() else None
        live = [x for x in self.by_scope.get(scope, {}).values() if x.alive()]
        near = None
        if live:
            sims = np.stack([x.vec for x in live]) @ vec
            i = int(np.argmax(sims))
            near = (float(sims[i]), live[i].response, live[i].model, live[i].prompt, live[i].key)
        return ex, near

    async def put(self, key, scope, prompt, vec, response, model, *, tenant="", ttl=86400, tags=()):
        await self.delete(key)
        if len(self.by_key) >= self.max_entries:
            await self.delete(next(iter(self.by_key)))
        e = Entry(key, scope, tenant, prompt, vec, response, model, time.time(), ttl, tuple(tags))
        self.by_key[key] = e
        self.by_scope.setdefault(scope, {})[key] = e

    async def delete(self, key: str) -> bool:
        e = self.by_key.pop(key, None)
        if e:
            self.by_scope.get(e.scope, {}).pop(key, None)
        return e is not None

    async def invalidate(self, tenant: str, tags: list[str]) -> int:
        doomed = [k for k, e in self.by_key.items() if e.tenant == tenant and set(e.tags) & set(tags)]
        for k in doomed:
            await self.delete(k)
        return len(doomed)

    async def size(self) -> int:
        return len(self.by_key)


class PgVectorStore:
    def __init__(self, pool, write_pool=None):
        self.pool, self.wpool = pool, write_pool or pool

    async def search(self, key: str, scope: str, vec: np.ndarray):
        """Exact + nearest-neighbour lookup in ONE round trip, honouring per-entry TTL."""
        rows = await self.pool.fetch(
            "(SELECT true AS exact, 1.0::float8 AS sim, response, model, prompt, exact_key FROM cache_entries "
            " WHERE exact_key=$1 AND created_at > now() - make_interval(secs => ttl_s)) "
            "UNION ALL "
            "(SELECT false, 1 - (embedding <=> $3::vector), response, model, prompt, exact_key FROM cache_entries "
            " WHERE scope=$2 AND created_at > now() - make_interval(secs => ttl_s) "
            " ORDER BY embedding <=> $3::vector LIMIT 1)",
            key, scope, _vec_literal(vec))
        ex = next(((r["response"], r["model"]) for r in rows if r["exact"]), None)
        near = next(((float(r["sim"]), r["response"], r["model"], r["prompt"], r["exact_key"])
                     for r in rows if not r["exact"]), None)
        return ex, near

    async def put(self, key, scope, prompt, vec, response, model, *, tenant="", ttl=86400, tags=()):
        await self.wpool.execute(
            "INSERT INTO cache_entries(exact_key, scope, prompt, embedding, response, model, tenant, ttl_s, tags) "
            "VALUES ($1,$2,$3,$4::vector,$5,$6,$7,$8,$9) ON CONFLICT (exact_key) DO UPDATE SET "
            "response=EXCLUDED.response, model=EXCLUDED.model, ttl_s=EXCLUDED.ttl_s, tags=EXCLUDED.tags, "
            "created_at=now()",
            key, scope, prompt, _vec_literal(vec), response, model, tenant, ttl, list(tags))

    async def delete(self, key: str) -> bool:
        return (await self.wpool.execute("DELETE FROM cache_entries WHERE exact_key=$1", key)) != "DELETE 0"

    async def invalidate(self, tenant: str, tags: list[str]) -> int:
        res = await self.wpool.execute("DELETE FROM cache_entries WHERE tenant=$1 AND tags && $2::text[]",
                                       tenant, tags)
        return int(res.split()[-1])

    async def size(self) -> int:
        return await self.pool.fetchval("SELECT count(*) FROM cache_entries")


def _vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in v.tolist()) + "]"


class SemanticCache:
    def __init__(self, store, embedder=None, threshold: float | None = None):
        self.store = store
        self.embedder = embedder or make_embedder()
        self.threshold = threshold if threshold is not None else settings.cache_threshold
        self.hits = self.misses = 0
        # per-process hot exact cache: key -> (response, model, stored_at, ttl)
        self.l1: OrderedDict[str, tuple[str, str, float, int]] = OrderedDict()
        self.l1_max = 10_000

    def _l1_put(self, key: str, response: str, model: str, ttl: int) -> None:
        self.l1[key] = (response, model, time.time(), ttl)
        self.l1.move_to_end(key)
        if len(self.l1) > self.l1_max:
            self.l1.popitem(last=False)

    async def lookup(self, scope: str, prompt: str, threshold: float | None = None):
        threshold = self.threshold if threshold is None else threshold
        key = _exact_key(scope, prompt)
        e = self.l1.get(key)
        if e and time.time() - e[2] < e[3]:  # L1: no network at all
            self.hits += 1
            return CacheHit(e[0], e[1], 1.0, "exact", key), None
        vec = self.embedder.embed(prompt)
        ex, near = await self.store.search(key, scope, vec)
        if ex:
            self.hits += 1
            return CacheHit(ex[0], ex[1], 1.0, "exact", key), vec
        if near and near[0] >= threshold and entities(prompt) == entities(near[3]):
            self.hits += 1
            return CacheHit(near[1], near[2], near[0], "semantic", near[4]), vec
        self.misses += 1
        return None, vec

    async def store_response(self, scope: str, prompt: str, vec, response: str, model: str, *,
                             tenant: str = "", tags: tuple = ()) -> None:
        if vec is None:
            vec = self.embedder.embed(prompt)
        ttl, _ = freshness(prompt)
        key = _exact_key(scope, prompt)
        self._l1_put(key, response, model, ttl)
        await self.store.put(key, scope, prompt, vec, response, model, tenant=tenant, ttl=ttl, tags=tags)

    async def delete(self, key: str) -> bool:
        self.l1.pop(key, None)
        return await self.store.delete(key)

    async def invalidate(self, tenant: str, tags: list[str]) -> int:
        self.l1.clear()  # cheap and safe: L1 is only a hot copy
        return await self.store.invalidate(tenant, tags)
