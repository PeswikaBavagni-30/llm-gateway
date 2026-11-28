"""Cost-aware routing.

1. Classify the task (simple / code / reasoning) with cheap heuristics, which take microseconds.
2. Map the task + tenant policy to a minimum tier.
3. Score eligible models: cost, observed latency and health. Lower is better.
4. Return an ordered fallback chain: best first, then alternates across providers.
"""
from __future__ import annotations

import re

from . import models as M
from .breaker import CircuitBreaker
from .tokens import count_messages

_CODE = re.compile(r"```|\bdef |\bclass |\bfunction\b|\bSELECT\b|\bimport |stack ?trace|exception|\bregex\b|"
                   r"\bbug\b|compile|typescript|python|javascript|\bsql\b|refactor", re.I)
_REASON = re.compile(r"\bprove\b|step[- ]by[- ]step|\banaly[sz]e\b|\bcompare\b|trade-?offs?|\bderive\b|"
                     r"\bplan\b|\bstrategy\b|\bwhy\b|evaluate|architecture|design a", re.I)

TASK_TIER = {"simple": "small", "code": "mid", "reasoning": "large", "tool_use": "mid"}
POLICY_WEIGHTS = {  # (cost, latency, quality)
    "cost": (0.7, 0.2, 0.1),
    "balanced": (0.4, 0.3, 0.3),
    "quality": (0.1, 0.2, 0.7),
    "latency": (0.2, 0.7, 0.1),
}


def classify(messages: list[dict], has_tools: bool = False) -> str:
    if has_tools or any(m["role"] == "tool" for m in messages):
        return "tool_use"
    text = " ".join(m.get("content") or "" for m in messages if m["role"] not in ("assistant", "tool"))
    if _CODE.search(text):
        return "code"
    if _REASON.search(text) or count_messages(messages) > 3000:
        return "reasoning"
    return "simple"


class Router:
    def __init__(self, breaker: CircuitBreaker, providers: dict):
        self.breaker, self.providers = breaker, providers

    def _score(self, spec: M.ModelSpec, weights, est_in: int) -> float:
        wc, wl, wq = weights
        cost = spec.cost(est_in, 400)  # assume ~400 output tokens for ranking
        h = self.breaker.h.get(spec.provider)
        ttft = (h.ewma_ttft_ms if h and h.ewma_ttft_ms else spec.ttft_ms)
        lat = ttft + 400 / spec.tok_per_s * 1000
        penalty = 0.5 if self.breaker.state(spec.provider) == "half_open" else 0.0
        # normalise each axis to roughly 0..1
        return wc * min(cost / 0.02, 1) + wl * min(lat / 10_000, 1) + wq * (1 - spec.quality) + penalty

    def route(self, requested: str, messages: list[dict], policy: str = "balanced",
              allowed: list[str] | None = None, *, hard_allowed: set[str] | None = None,
              is_demoted=None, has_tools: bool = False) -> tuple[list[M.ModelSpec], str, list[str]]:
        """Returns (fallback chain, task class, models skipped because of measured low quality).

        Order of constraints: data policy (hard) > tenant allow-list (hard) > quality demotion
        (soft: ignored if it would leave nothing) > cost/latency/quality scoring.
        """
        task = classify(messages, has_tools)
        pool = [m for m in M.CATALOG.values()
                if (not allowed or m.name in allowed) and (hard_allowed is None or m.name in hard_allowed)]
        if not pool:
            raise PermissionError("no model satisfies the tenant's data policy")
        skipped: list[str] = []
        if requested and requested != "auto":
            spec = M.get(requested)
            if spec is None:
                raise KeyError(requested)
            if spec not in pool:
                raise PermissionError(f"model '{requested}' is not permitted by the tenant's data policy")
            # explicit model: honour it, fall back to same-or-higher tier on other providers
            rank = M.TIER_ORDER.index(spec.tier)
            alts = [m for m in pool if m.name != spec.name and m.provider != spec.provider
                    and M.TIER_ORDER.index(m.tier) >= rank]
            alts.sort(key=lambda m: (M.TIER_ORDER.index(m.tier), self._score(m, POLICY_WEIGHTS[policy], 500)))
            chain = [spec] + alts
        else:
            min_tier = TASK_TIER[task]
            if policy == "quality":
                min_tier = M.TIER_ORDER[min(M.TIER_ORDER.index(min_tier) + 1, 2)]
            rank = M.TIER_ORDER.index(min_tier)
            est_in = count_messages(messages)
            w = POLICY_WEIGHTS.get(policy, POLICY_WEIGHTS["balanced"])
            eligible = [m for m in pool if M.TIER_ORDER.index(m.tier) >= rank] or pool
            if is_demoted:
                good = [m for m in eligible if not is_demoted(task, m.name)]
                skipped = [m.name for m in eligible if m not in good]
                if not good:  # every option failed the quality floor: fall back to stronger tiers
                    good = [m for m in pool if not is_demoted(task, m.name)] or eligible
                eligible = good
            chain = sorted(eligible, key=lambda m: self._score(m, w, est_in))
        healthy = [m for m in chain if self.breaker.allow(m.provider)]
        return (healthy or chain)[:4], task, skipped
