"""Quality-verified routing and cache safety.

Cheap models save money, but nobody knows whether answers got worse. This module
measures it continuously:

* Shadow evaluation: a sample of served requests is re-run on the *reference*
  model (the best model the tenant's data policy allows). An LLM judge scores
  the served answer against the reference, giving 0..1 per (task, model).
* Auto-demotion: once a (task, model) route has enough samples and its mean score
  is below the tenant's quality floor, the router stops using it for that task.
* Cache verification: a sample of semantic cache hits is re-answered fresh and
  judged for equivalence. That measures the cache's false-hit rate, and the
  similarity threshold for that route tightens automatically when it is too high.

When the judge's provider is a mock (no API key), a *simulated* judge produces
scores from the catalog's quality priors so the whole loop can be demoed for
free. Real judging is used as soon as the judge model has a real key.
"""
from __future__ import annotations

import random
import re

from . import models as M
from .config import settings
from .providers.base import ProviderError

JUDGE_PROMPT = """You are grading an AI assistant's answer against a reference answer from a stronger model.

Question:
{question}

Reference answer:
{reference}

Candidate answer:
{candidate}

How well does the candidate answer the question compared with the reference (correctness,
completeness, usefulness)? A candidate that is as good or better scores 10. Reply with only an
integer from 1 to 10."""

EQUIV_PROMPT = """Question:
{question}

Answer A:
{a}

Answer B:
{b}

Would answer A be a correct and acceptable reply to the question, given answer B is a fresh,
trusted answer? Reply with only YES or NO."""


async def complete(providers: dict, spec: M.ModelSpec, messages: list[dict], max_tokens: int = 1024):
    """Non-streaming helper over the provider stream: (text, input_tokens, output_tokens)."""
    parts, tin, tout = [], 0, 0
    async for d in providers[spec.provider].stream(spec, messages, {"max_tokens": max_tokens}):
        parts.append(d.text)
        tin = d.input_tokens or tin
        tout = d.output_tokens or tout
    return "".join(parts), tin, tout


def simulated_quality(spec: M.ModelSpec, task: str, reference: M.ModelSpec) -> float:
    """Mock-mode judge: relative quality vs the reference, from catalog priors.
    Easy tasks narrow the gap; small models fall off on code and reasoning."""
    rel = spec.quality / reference.quality
    rel += {"simple": 0.12, "code": 0.0, "reasoning": -0.06}.get(task, 0.0)
    if spec.tier == "small" and task != "simple":
        rel -= 0.06
    return max(0.0, min(1.0, random.gauss(rel, 0.06)))


class Judge:
    def __init__(self, providers: dict):
        self.providers = providers
        self.spec = M.get(settings.judge_model) or M.reference_model(list(M.CATALOG.values()))

    @property
    def simulated(self) -> bool:
        return self.providers[self.spec.provider].is_mock

    async def score(self, question: str, reference: str, candidate: str, *, served: M.ModelSpec,
                    ref_spec: M.ModelSpec, task: str) -> tuple[float, float]:
        """Returns (score 0..1, judge cost USD)."""
        if self.simulated:
            return simulated_quality(served, task, ref_spec), 0.0
        prompt = JUDGE_PROMPT.format(question=question, reference=reference, candidate=candidate)
        text, tin, tout = await complete(self.providers, self.spec, [{"role": "user", "content": prompt}], 16)
        m = re.search(r"\b(10|[1-9])\b", text)
        if not m:
            raise ValueError(f"unparseable judge reply: {text[:50]!r}")
        return int(m.group(1)) / 10, self.spec.cost(tin, tout)

    async def equivalent(self, question: str, cached: str, fresh: str, *, similarity: float) -> tuple[bool, float]:
        if self.simulated:
            # false-hit probability grows as similarity approaches the threshold
            return random.random() > max(0.0, min(0.5, (0.97 - similarity) * 1.5)), 0.0
        prompt = EQUIV_PROMPT.format(question=question, a=cached, b=fresh)
        text, tin, tout = await complete(self.providers, self.spec, [{"role": "user", "content": prompt}], 4)
        return text.strip().upper().startswith("YES"), self.spec.cost(tin, tout)


class QualityStore:
    """Per-(task, model) judge scores, shared via KV, with an in-process snapshot so the
    router reads it with zero I/O.

    * Exponentially decayed statistics (window = QUALITY_WINDOW samples): models change, so old
      verdicts fade and a re-probed model can recover.
    * Demotion requires statistical confidence: the one-sided 95% upper bound of the mean must
      be below the floor, so a few unlucky samples can't flap a route.
    """

    Z = 1.645          # one-sided 95%
    MIN_SD = 0.05      # don't trust near-zero variance from small samples

    def __init__(self, kv):
        self.kv = kv
        self.snap: dict[tuple[str, str], tuple[float, float, float]] = {}  # -> (n_eff, mean, sd)

    @staticmethod
    def _stats(n: float, s: float, ss: float) -> tuple[float, float]:
        mean = s / n
        var = max(ss / n - mean * mean, 0.0) * (n / (n - 1) if n > 1 else 1.0)
        return mean, max(var ** 0.5, QualityStore.MIN_SD)

    async def record(self, task: str, model: str, score: float) -> None:
        key = f"q:{task}:{model}"
        h = await self.kv.hgetall(key)
        d = 1 - 1 / settings.quality_window
        n = float(h.get("n", 0)) * d + 1
        s = float(h.get("sum", 0)) * d + score
        ss = float(h.get("sumsq", 0)) * d + score * score
        await self.kv.hset(key, {"n": n, "sum": s, "sumsq": ss})
        await self.kv.hincr(key, "total", 1)
        self.snap[(task, model)] = (n, *self._stats(n, s, ss))

    async def record_feedback(self, task: str, model: str, good: bool) -> None:
        await self.kv.hincr(f"q:{task}:{model}", "fb_good" if good else "fb_bad", 1)

    async def add_eval_spend(self, usd: float) -> None:
        if usd:
            await self.kv.hincr("q:meta", "eval_usd", usd)

    async def refresh(self) -> dict:
        out = {}
        for key in await self.kv.keys("q:"):
            if key == "q:meta":
                continue
            _, task, model = key.split(":", 2)
            h = await self.kv.hgetall(key)
            n = float(h.get("n", 0))
            row = {"n": n, "total": int(float(h.get("total", h.get("n", 0)))), "mean": None, "sd": None,
                   "fb_good": int(float(h.get("fb_good", 0))), "fb_bad": int(float(h.get("fb_bad", 0)))}
            if n:
                mean, sd = self._stats(n, float(h.get("sum", 0)), float(h.get("sumsq", 0)))
                row.update(mean=mean, sd=sd)
                self.snap[(task, model)] = (n, mean, sd)
            out[(task, model)] = row
        return out

    def interval(self, task: str, model: str) -> tuple[float, float] | None:
        n, mean, sd = self.snap.get((task, model), (0, None, None))
        if not n:
            return None
        half = self.Z * sd / n ** 0.5
        return max(0.0, mean - half), min(1.0, mean + half)

    def demoted(self, task: str, model: str, floor: float) -> bool:
        n = self.snap.get((task, model), (0,))[0]
        if n < settings.quality_min_samples:
            return False
        lo_hi = self.interval(task, model)
        return lo_hi is not None and lo_hi[1] < floor   # confidently below the floor

    def estimate(self, task: str, model: str) -> float | None:
        n, mean, _ = self.snap.get((task, model), (0, None, None))
        return mean if n >= settings.quality_min_samples else None

    async def reset(self) -> None:
        await self.kv.delete(*(await self.kv.keys("q:")))
        self.snap.clear()


class CacheSafety:
    """Tracks verified cache hits per route and tightens that route's threshold
    when its measured false-hit rate is too high."""

    def __init__(self, kv, base_threshold: float):
        self.kv, self.base = kv, base_threshold
        self.snap: dict[str, tuple[int, int]] = {}  # route -> (verified, false)

    async def record(self, route: str, false_hit: bool, source: str) -> None:
        key = f"cs:{route}"
        v = await self.kv.hincr(key, "verified", 1)
        f = await self.kv.hincr(key, "false", 1 if false_hit else 0)
        await self.kv.hincr(key, f"src_{source}", 1)
        self.snap[route] = (int(v), int(f))

    def threshold_for(self, route: str, base: float | None = None) -> float:
        base = self.base if base is None else base
        v, f = self.snap.get(route, (0, 0))
        if v < 10:
            return base
        rate = f / v
        # +0.03 for every 2 points of false-hit rate above 2%, capped below 1.0
        steps = max(0, int((rate - 0.02) / 0.02) + (1 if rate > 0.02 else 0))
        return min(0.98, base + 0.03 * steps)

    async def report(self) -> dict:
        out = {}
        for key in await self.kv.keys("cs:"):
            h = await self.kv.hgetall(key)
            route = key[3:]
            v, f = int(float(h.get("verified", 0))), int(float(h.get("false", 0)))
            self.snap[route] = (v, f)
            out[route] = {"verified": v, "false_hits": f, "false_hit_rate": round(f / v, 4) if v else None,
                          "threshold": round(self.threshold_for(route), 3),
                          "from_feedback": int(float(h.get("src_feedback", 0))),
                          "from_judge": int(float(h.get("src_judge", 0)))}
        return out


async def shadow_evaluate(*, providers, judge: Judge, store: QualityStore, messages, served: M.ModelSpec,
                          served_text: str, task: str, ref_spec: M.ModelSpec) -> None:
    """Re-run on the reference model and judge. `messages` are already PII-redacted and
    `ref_spec` comes from the tenant's policy-allowed pool, so evaluation never
    sends data anywhere the request itself couldn't go."""
    try:
        ref_text, tin, tout = await complete(providers, ref_spec, messages)
        question = messages[-1]["content"]
        score, judge_cost = await judge.score(question, ref_text, served_text, served=served,
                                              ref_spec=ref_spec, task=task)
        await store.record(task, served.name, score)
        await store.add_eval_spend(ref_spec.cost(tin, tout) + judge_cost)
    except (ProviderError, ValueError) as e:
        print(f"[shadow] skipped: {e}")


async def verify_cache_hit(*, providers, judge: Judge, safety: CacheSafety, qstore: QualityStore, cache, messages,
                           spec: M.ModelSpec,
                           cached_text: str, similarity: float, route: str, cache_key: str) -> None:
    try:
        fresh, tin, tout = await complete(providers, spec, messages)
        ok, judge_cost = await judge.equivalent(messages[-1]["content"], cached_text, fresh, similarity=similarity)
        await safety.record(route, false_hit=not ok, source="judge")
        if not ok:
            await cache.delete(cache_key)  # never serve a known-bad answer again
        await qstore.add_eval_spend(spec.cost(tin, tout) + judge_cost)
    except (ProviderError, ValueError) as e:
        print(f"[cache-verify] skipped: {e}")



async def probe_demoted(*, providers, judge: Judge, store: QualityStore, messages, candidate: M.ModelSpec,
                        task: str, ref_spec: M.ModelSpec) -> None:
    """Re-test a demoted model in the background (users never see its answer), so a model
    that improved, or was demoted by bad luck, can earn its way back."""
    try:
        cand_text, tin_c, tout_c = await complete(providers, candidate, messages)
        ref_text, tin, tout = await complete(providers, ref_spec, messages)
        score, judge_cost = await judge.score(messages[-1]["content"], ref_text, cand_text, served=candidate,
                                              ref_spec=ref_spec, task=task)
        await store.record(task, candidate.name, score)
        await store.add_eval_spend(candidate.cost(tin_c, tout_c) + ref_spec.cost(tin, tout) + judge_cost)
    except (ProviderError, ValueError) as e:
        print(f"[probe] skipped: {e}")
