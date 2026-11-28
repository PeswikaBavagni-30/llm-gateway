"""Per-provider circuit breaker + latency/health tracking used by the router."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Health:
    failures: int = 0               # consecutive failures
    opened_at: float = 0.0
    ewma_ttft_ms: float | None = None
    total: int = 0
    errors: int = 0
    recent: list = field(default_factory=list)  # last 50 outcomes (1=ok)


class CircuitBreaker:
    def __init__(self, threshold: int = 3, cooldown_s: float = 20.0):
        self.threshold, self.cooldown_s = threshold, cooldown_s
        self.h: dict[str, Health] = {}

    def _get(self, p: str) -> Health:
        return self.h.setdefault(p, Health())

    def state(self, p: str) -> str:
        h = self._get(p)
        if h.failures < self.threshold:
            return "closed"
        return "half_open" if time.monotonic() - h.opened_at >= self.cooldown_s else "open"

    def allow(self, p: str) -> bool:
        return self.state(p) != "open"   # half-open lets a probe request through

    def success(self, p: str, ttft_ms: float) -> None:
        h = self._get(p)
        h.failures = 0
        h.total += 1
        h.ewma_ttft_ms = ttft_ms if h.ewma_ttft_ms is None else 0.8 * h.ewma_ttft_ms + 0.2 * ttft_ms
        h.recent = (h.recent + [1])[-50:]

    def failure(self, p: str) -> None:
        h = self._get(p)
        h.failures += 1
        h.total += 1
        h.errors += 1
        h.recent = (h.recent + [0])[-50:]
        if h.failures >= self.threshold:
            h.opened_at = time.monotonic()

    def snapshot(self) -> dict:
        out = {}
        for p, h in self.h.items():
            out[p] = {"state": self.state(p), "ewma_ttft_ms": round(h.ewma_ttft_ms or 0, 1),
                      "success_rate": round(sum(h.recent) / len(h.recent), 3) if h.recent else None,
                      "requests": h.total, "errors": h.errors}
        return out
