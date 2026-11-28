"""Aggregations for the admin dashboard."""
from __future__ import annotations

import time
from collections import defaultdict

from .store import UsageRecord


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


def overview(recs: list[UsageRecord], window: int) -> dict:
    ok = [r for r in recs if r.status == 200]
    cost = sum(r.cost_usd for r in ok)
    baseline = sum(r.baseline_cost_usd for r in ok)
    hits = [r for r in ok if r.cache in ("exact", "semantic")]
    lookups = [r for r in ok if r.cache != "off"]
    upstream = [r for r in ok if r.provider != "cache"]

    buckets = 30
    width = max(window / buckets, 1)
    now = time.time()
    series = [{"t": now - window + (i + 1) * width, "requests": 0, "errors": 0, "cache_hits": 0,
               "cost": 0.0, "baseline": 0.0} for i in range(buckets)]
    for r in recs:
        i = min(int((r.ts - (now - window)) / width), buckets - 1)
        if i < 0:
            continue
        b = series[i]
        b["requests"] += 1
        b["errors"] += r.status != 200
        b["cache_hits"] += r.cache in ("exact", "semantic")
        b["cost"] += r.cost_usd
        b["baseline"] += r.baseline_cost_usd

    def group(key):
        g = defaultdict(lambda: {"requests": 0, "cost_usd": 0.0, "baseline_usd": 0.0, "tokens": 0, "lat": []})
        for r in ok:
            e = g[key(r)]
            e["requests"] += 1
            e["cost_usd"] += r.cost_usd
            e["baseline_usd"] += r.baseline_cost_usd
            e["tokens"] += r.input_tokens + r.output_tokens
            e["lat"].append(r.latency_ms)
        return {k: {**{kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "lat"},
                    "p95_ms": pct(v["lat"], 95)} for k, v in sorted(g.items(), key=lambda kv: -kv[1]["requests"])}

    return {
        "window_s": window,
        "totals": {
            "requests": len(recs),
            "errors": len(recs) - len(ok),
            "rps": round(len(recs) / window, 3),
            "cost_usd": round(cost, 6),
            "baseline_cost_usd": round(baseline, 6),
            "saved_usd": round(baseline - cost, 6),
            "savings_pct": round(100 * (1 - cost / baseline), 2) if baseline else 0.0,
            "cache_hit_rate": round(len(hits) / len(lookups), 4) if lookups else 0.0,
            "fallbacks": sum(r.fallbacks for r in recs),
            "pii_redacted": sum(r.pii_found for r in recs),
            "tokens": sum(r.input_tokens + r.output_tokens for r in ok),
        },
        "overhead_ms": {p: pct([r.overhead_ms for r in upstream], v) for p, v in
                        (("p50", 50), ("p95", 95), ("p99", 99))},
        "latency_ms": {p: pct([r.latency_ms for r in upstream], v) for p, v in
                       (("p50", 50), ("p95", 95), ("p99", 99))},
        "ttft_ms": {p: pct([r.ttft_ms for r in upstream], v) for p, v in (("p50", 50), ("p95", 95))},
        "series": series,
        "by_model": group(lambda r: r.model if r.provider != "cache" else "cache"),
        "by_tenant": group(lambda r: r.tenant_id),
        "by_task": group(lambda r: r.task),
        "by_task_model": group(lambda r: f"{r.task}|{'cache' if r.provider == 'cache' else r.model}"),
    }
