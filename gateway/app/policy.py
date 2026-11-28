"""Data-residency policy routing.

Per-tenant rules decide WHERE a request may be processed, before any routing
optimisation. Policies are hard constraints; cost/quality preferences never
override them.

  allowed_regions: e.g. ["eu", "local"]. Every request must stay in these regions.
  pii_policy:
    "redact"       PII is masked, then the request may go to any allowed region (default)
    "self_hosted"  requests that contain PII may ONLY go to self-hosted models (region "local")
    "block"        requests containing PII are rejected

Every request records the policy in force and where it was actually processed,
so compliance can be audited independently of the routing code (see `violation`).
"""
from __future__ import annotations

from dataclasses import dataclass

from . import models as M


@dataclass
class PolicyDecision:
    allowed: set[str] | None      # model names permitted (None = no restriction)
    note: str                     # human-readable reason, logged per request
    blocked: bool = False


def decide(tenant, pii_found: int) -> PolicyDecision:
    pool = list(M.CATALOG.values())
    notes = []
    if tenant.allowed_regions:
        pool = [m for m in pool if M.region_of(m) in tenant.allowed_regions]
        notes.append("regions=" + "+".join(tenant.allowed_regions))
    if pii_found:
        if tenant.pii_policy == "block":
            return PolicyDecision(set(), "pii-blocked", blocked=True)
        if tenant.pii_policy == "self_hosted":
            pool = [m for m in pool if M.region_of(m) == "local"]
            notes.append("pii->self-hosted")
        else:
            notes.append("pii-redacted")
    if not notes:
        return PolicyDecision(None, "unrestricted")
    return PolicyDecision({m.name for m in pool}, ",".join(notes))


def violation(rec) -> str | None:
    """Independent audit of a logged request against the policy recorded with it."""
    if rec.status != 200 or rec.provider == "cache":
        return None  # nothing left the gateway
    allowed = [r for r in (rec.allowed_regions or "").split("+") if r]
    if allowed and rec.region not in allowed:
        return f"processed in '{rec.region}', allowed {allowed}"
    if rec.pii_found and rec.data_policy == "self_hosted" and rec.region != "local":
        return f"PII processed in '{rec.region}' under self_hosted policy"
    if rec.pii_found and rec.data_policy == "block":
        return "PII request served under block policy"
    return None
