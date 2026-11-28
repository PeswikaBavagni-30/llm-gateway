"""End-to-end benchmark against a running gateway (mock providers => zero spend).

Measures:
  * cost savings vs. sending everything to the baseline model with no cache
  * gateway overhead (time inside the gateway, excluding upstream) p50/p95/p99
  * throughput at the given concurrency

    python loadtest/benchmark.py --n 3000 --concurrency 64
"""
import argparse
import asyncio
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gateway"))
from app.traffic import sample  # noqa: E402


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p / 100))] if v else 0


async def main(base: str, n: int, conc: int, admin: str) -> None:
    sem = asyncio.Semaphore(conc)
    overhead, status = [], {}
    limits = httpx.Limits(max_connections=conc, max_keepalive_connections=conc)
    async with httpx.AsyncClient(base_url=base, timeout=120, limits=limits) as c:
        A = {"x-admin-token": admin}
        # dedicated tenant with high limits, balanced routing (the realistic default)
        r = await c.post("/admin/tenants", headers=A, json={"id": f"bench-{int(time.time())}", "name": "Benchmark",
                         "rpm": 10**6, "tpm": 10**9, "monthly_budget_usd": 10**6, "routing_policy": "balanced"})
        key = r.json()["api_key"]
        before = (await c.get("/admin/overview?window=86400", headers=A)).json()["totals"]

        hits = {"n": 0}

        async def one():
            prompt, _, _ = sample()
            async with sem:
                r = await c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                                 json={"model": "auto", "messages": [{"role": "user", "content": prompt}]})
            status[r.status_code] = status.get(r.status_code, 0) + 1
            if r.status_code == 200:
                if r.headers["x-gateway-cache"] == "miss":
                    overhead.append(float(r.headers["x-gateway-overhead-ms"]))  # proxied requests only
                else:
                    hits["n"] += 1

        t0 = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(n)))
        dt = time.perf_counter() - t0
        await asyncio.sleep(1.0)  # let async accounting flush
        after = (await c.get("/admin/overview?window=86400", headers=A)).json()

    cost = after["totals"]["cost_usd"] - before["cost_usd"]
    base_cost = after["totals"]["baseline_cost_usd"] - before["baseline_cost_usd"]
    print(f"requests       {n}  in {dt:.1f}s  ->  {n / dt:.0f} req/s @ concurrency {conc}")
    print(f"status codes   {status}")
    print(f"overhead (ms)  p50={pct(overhead, 50):.2f}  p95={pct(overhead, 95):.2f}  p99={pct(overhead, 99):.2f}")
    print(f"cost           ${cost:.4f}  vs baseline ${base_cost:.4f}  ->  "
          f"{100 * (1 - cost / base_cost) if base_cost else 0:.1f}% saved")
    print(f"cache hit rate {100 * hits['n'] / max(1, status.get(200, 0)):.1f}% (this run)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--admin", default=os.getenv("ADMIN_TOKEN", "admin-dev"))
    a = ap.parse_args()
    asyncio.run(main(a.base, a.n, a.concurrency, a.admin))
