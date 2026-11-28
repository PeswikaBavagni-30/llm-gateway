"""Print the differentiating-feature reports from a running gateway (for demos and README numbers).

    python loadtest/feature_report.py [--base http://localhost:8080]
"""
import argparse
import os

import httpx


def main(base: str, admin: str) -> None:
    c = httpx.Client(base_url=base, headers={"x-admin-token": admin}, timeout=60)
    q = c.get("/admin/quality").json()
    print("QUALITY-VERIFIED SAVINGS", q["headline"], "| judge:", q["judge"])
    for m in q["matrix"]:
        print(f"   {m['task']:9s} {m['model']:18s} n={m['total_samples']:<4d} "
              f"quality={m['quality']} ci95={m['ci95']}  {m['status']}")
    for route, v in q["cache_safety"].items():
        print(f"   cache {route:24s} verified={v['verified']} false={v['false_hits']} threshold={v['threshold']}")
    w = c.get("/admin/workflows").json()
    print("COST PER OUTCOME")
    for n, g in w["by_workflow"].items():
        print(f"   {n:16s} runs={g['runs']} success_rate={g['success_rate']} avg_calls={g['avg_calls_per_run']} "
              f"cost/run=${g['avg_cost_per_run']} cost/success=${g['cost_per_success']} roi={g['roi']} "
              f"stopped={g['kill_reasons']}")
    comp = c.get("/admin/compliance").json()
    print(f"DATA RESIDENCY audited={comp['audited_requests']} violations={comp['violations']}")
    for t, v in comp["tenants"].items():
        print(f"   {t:14s} policy={v['policy'] or '-':11s} regions={v['allowed_regions'] or 'any':9s} "
              f"by_region={v['by_region']} pii->{v['pii_by_region']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument("--admin", default=os.getenv("ADMIN_TOKEN", "admin-dev"))
    a = ap.parse_args()
    main(a.base, a.admin)
