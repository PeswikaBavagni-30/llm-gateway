"""Workflow (agent run) tracking: cost per business outcome + runaway-agent protection.

An agent or multi-step feature makes many LLM calls for ONE piece of business
value (a resolved ticket, a generated report). Clients tag calls with:

    x-workflow-id:          unique id of this run (required to enable tracking)
    x-workflow-name:        the kind of work, e.g. "support-ticket" (groups the report)
    x-workflow-budget-usd:  hard $ cap for this run (optional)
    x-workflow-max-calls:   hard cap on LLM calls (optional)

The gateway then
  * accumulates cost/calls per run,
  * kills runs that exceed budget/call caps or loop (same prompt repeated N times),
  * downgrades to the cheapest acceptable models once a run passes 80% of its budget,
  * reports cost per *successful outcome* once the client posts the outcome.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from .config import settings

TTL = 7 * 86400
INDEX = "wf:index"


@dataclass
class Decision:
    ok: bool
    reason: str = ""          # budget | max_calls | loop | killed
    degrade: bool = False     # route to cheapest acceptable models
    state: dict | None = None


def prompt_hash(text: str) -> str:
    return hashlib.blake2b(text.strip().lower().encode(), digest_size=8).hexdigest()


class WorkflowTracker:
    def __init__(self, kv):
        self.kv = kv

    async def check(self, *, wf_id: str, tenant: str, name: str, budget: float | None,
                    max_calls: int | None, phash: str) -> Decision:
        key = f"wf:{wf_id}"
        st = await self.kv.hgetall(key)
        now = time.time()
        if not st:
            st = {"id": wf_id, "tenant": tenant, "name": name or "unnamed", "calls": "0", "cost": "0",
                  "status": "running", "started": str(now), "budget": str(budget or 0),
                  "max_calls": str(max_calls or 0)}
            await self.kv.hset(key, st)
            await self.kv.expire(key, TTL)
        if st.get("tenant") != tenant:
            return Decision(False, "forbidden", state=st)
        if st.get("status") == "killed":
            return Decision(False, st.get("kill_reason", "killed"), state=st)
        budget = float(st.get("budget") or 0)
        max_calls = int(float(st.get("max_calls") or 0))
        cost, calls = float(st.get("cost", 0)), int(float(st.get("calls", 0)))
        if budget and cost >= budget:
            return await self._kill(wf_id, "budget", st)
        if max_calls and calls >= max_calls:
            return await self._kill(wf_id, "max_calls", st)
        repeats = await self.kv.hincr(f"{key}:loop", phash, 1)
        await self.kv.expire(f"{key}:loop", TTL)
        if repeats >= settings.workflow_loop_threshold:
            return await self._kill(wf_id, "loop", st)
        await self.kv.hincr(key, "calls", 1)
        await self.kv.hset(key, {"last": now})
        await self.kv.zadd(INDEX, wf_id, now)
        return Decision(True, degrade=bool(budget and cost >= settings.workflow_degrade_at * budget), state=st)

    async def _kill(self, wf_id: str, reason: str, st: dict) -> Decision:
        await self.kv.hset(f"wf:{wf_id}", {"status": "killed", "kill_reason": reason, "last": time.time()})
        await self.kv.hincr(f"wf:{wf_id}", "blocked_calls", 1)
        return Decision(False, reason, state=st)

    async def add_cost(self, wf_id: str, usd: float, saved_by_cache: bool = False) -> None:
        await self.kv.hincr(f"wf:{wf_id}", "cost", usd)
        if saved_by_cache:
            await self.kv.hincr(f"wf:{wf_id}", "cache_hits", 1)

    async def outcome(self, wf_id: str, tenant: str, outcome: str, success: bool, value_usd: float = 0.0) -> dict | None:
        st = await self.kv.hgetall(f"wf:{wf_id}")
        if not st or st.get("tenant") != tenant:
            return None
        status = st["status"] if st.get("status") == "killed" else "completed"
        await self.kv.hset(f"wf:{wf_id}", {"outcome": outcome, "success": int(success), "status": status,
                                           "value_usd": value_usd, "ended": time.time()})
        return await self.kv.hgetall(f"wf:{wf_id}")

    async def kill(self, wf_id: str) -> bool:
        st = await self.kv.hgetall(f"wf:{wf_id}")
        if not st:
            return False
        await self._kill(wf_id, "manual", st)
        return True

    async def list(self, n: int = 500) -> list[dict]:
        out = []
        for wid in await self.kv.zrevrange(INDEX, n):
            st = await self.kv.hgetall(f"wf:{wid}")
            if st:
                out.append(_typed(st))
        return out

    async def report(self, n: int = 2000) -> dict:
        runs = await self.list(n)
        groups: dict[str, dict] = {}
        for r in runs:
            g = groups.setdefault(r["name"], {"runs": 0, "completed": 0, "successes": 0, "killed": 0,
                                              "cost_usd": 0.0, "value_usd": 0.0, "calls": 0, "kill_reasons": {}})
            g["runs"] += 1
            g["calls"] += r["calls"]
            g["cost_usd"] += r["cost"]
            g["value_usd"] += r.get("value_usd", 0.0)
            if r["status"] == "completed":
                g["completed"] += 1
            if r.get("success"):
                g["successes"] += 1
            if r["status"] == "killed":
                g["killed"] += 1
                kr = r.get("kill_reason", "?")
                g["kill_reasons"][kr] = g["kill_reasons"].get(kr, 0) + 1
        for g in groups.values():
            g["cost_usd"] = round(g["cost_usd"], 6)
            g["avg_cost_per_run"] = round(g["cost_usd"] / g["runs"], 6) if g["runs"] else 0
            g["avg_calls_per_run"] = round(g["calls"] / g["runs"], 2) if g["runs"] else 0
            # the number finance cares about: total spend (incl. failed runs) / successful outcomes
            g["cost_per_success"] = round(g["cost_usd"] / g["successes"], 6) if g["successes"] else None
            g["success_rate"] = round(g["successes"] / g["completed"], 3) if g["completed"] else None
            g["roi"] = round(g["value_usd"] / g["cost_usd"], 1) if g["cost_usd"] and g["value_usd"] else None
        return {"by_workflow": groups, "runs": runs[:100]}


def _typed(st: dict) -> dict:
    f = lambda k, d=0.0: float(st.get(k) or d)
    return {"id": st.get("id"), "tenant": st.get("tenant"), "name": st.get("name"), "status": st.get("status"),
            "calls": int(f("calls")), "cost": round(f("cost"), 6), "budget": f("budget"),
            "max_calls": int(f("max_calls")), "started": f("started"), "last": f("last", f("started")),
            "outcome": st.get("outcome"), "success": st.get("success") == "1", "value_usd": f("value_usd"),
            "kill_reason": st.get("kill_reason"), "blocked_calls": int(f("blocked_calls")),
            "cache_hits": int(f("cache_hits"))}
