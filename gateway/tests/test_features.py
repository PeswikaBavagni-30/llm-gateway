"""Tests for the differentiating features: quality-verified routing, workflow cost/outcomes,
agent guards, cache safety, and data-residency routing."""
import asyncio
import os
import time

os.environ.setdefault("MOCK_LATENCY_SCALE", "0.01")
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OLLAMA_URL", "REDIS_URL", "DATABASE_URL",
          "MOCK_UPSTREAM_URL", "OTEL_EXPORTER_OTLP_ENDPOINT"):
    os.environ.pop(k, None)

import pytest
from fastapi.testclient import TestClient

from app import models as M
from app.cache import freshness
from app.main import S, app

ADMIN = {"x-admin-token": "admin-dev"}
SUPPORT = {"Authorization": "Bearer gw-demo-support"}
SEARCH = {"Authorization": "Bearer gw-demo-search"}
RESEARCH = {"Authorization": "Bearer gw-demo-research"}
EU = {"Authorization": "Bearer gw-demo-eu"}
NOCACHE = {"x-gateway-cache": "off"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def chat(c, content, key=SUPPORT, headers=None, **kw):
    return c.post("/v1/chat/completions", headers={**key, **(headers or {})},
                  json={"model": kw.pop("model", "auto"), "messages": [{"role": "user", "content": content}], **kw})


def settle():
    time.sleep(0.3)  # background accounting / cache fill


# ---------------------------------------------------------------- workflows & agent guards
def test_workflow_cost_and_outcome(client):
    h = {"x-workflow-id": "wf-ticket-1", "x-workflow-name": "support-ticket", **NOCACHE}
    for q in ("Customer says the app crashes on login", "Draft a reply apologising", "Summarise the ticket"):
        assert chat(client, q, headers=h).status_code == 200
    settle()
    r = client.post("/v1/workflows/wf-ticket-1/outcome", headers=SUPPORT, json={"outcome": "resolved", "success": True})
    assert r.status_code == 200 and r.json()["calls"] == 3 and r.json()["cost_usd"] > 0
    rep = client.get("/admin/workflows", headers=ADMIN).json()["by_workflow"]["support-ticket"]
    assert rep["successes"] >= 1 and rep["cost_per_success"] > 0


def test_workflow_budget_kill_switch(client):
    h = {"x-workflow-id": "wf-budget", "x-workflow-name": "report", "x-workflow-budget-usd": "0.0000001", **NOCACHE}
    assert chat(client, "first step", headers=h).status_code == 200
    settle()
    r = chat(client, "second step", headers=h)
    assert r.status_code == 402 and r.json()["error"]["code"] == "workflow_budget"
    # once killed, stays killed
    assert chat(client, "third step", headers=h).status_code == 402 or chat(client, "x", headers=h).status_code in (402, 429)


def test_agent_loop_detection(client):
    h = {"x-workflow-id": "wf-loop", "x-workflow-name": "agent", **NOCACHE}
    codes = [chat(client, "Search the web for the answer", headers=h).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and 429 in codes
    st = client.get("/v1/workflows/wf-loop", headers=SUPPORT).json()
    assert st["status"] == "killed" and st["kill_reason"] == "loop"


def test_workflow_max_calls_and_manual_kill(client):
    h = {"x-workflow-id": "wf-max", "x-workflow-max-calls": "2", **NOCACHE}
    assert [chat(client, f"step {i}", headers=h).status_code for i in range(3)] == [200, 200, 429]
    h2 = {"x-workflow-id": "wf-manual", **NOCACHE}
    assert chat(client, "go", headers=h2).status_code == 200
    client.post("/admin/workflows/wf-manual/kill", headers=ADMIN)
    assert chat(client, "go again", headers=h2).json()["error"]["code"] == "workflow_manual"


def test_workflow_budget_degrades_to_cheaper_models(client):
    h = {"x-workflow-id": "wf-degrade", "x-workflow-budget-usd": "1.0", **NOCACHE}
    chat(client, "warm up", headers=h)
    asyncio.run(S.workflows.add_cost("wf-degrade", 0.85))  # 85% of budget spent
    r = chat(client, "Compare the trade-offs of Kafka and RabbitMQ", headers=h)
    assert r.status_code == 200 and r.headers.get("x-gateway-degraded") == "workflow-budget"


def test_workflow_isolated_between_tenants(client):
    chat(client, "hello", headers={"x-workflow-id": "wf-private", **NOCACHE})
    assert client.get("/v1/workflows/wf-private", headers=SEARCH).status_code == 404


# ---------------------------------------------------------------- quality-verified routing
def test_low_quality_model_is_demoted(client):
    # team-search uses the cost policy -> the cheapest acceptable model is chosen first
    r = chat(client, "Tell me a fun fact about otters", key=SEARCH, headers=NOCACHE)
    cheap = r.headers["x-gateway-model"]
    # judge results come in: that model is clearly worse than the reference on simple tasks
    for _ in range(15):
        asyncio.run(S.quality.record("simple", cheap, 0.55))
    r = chat(client, "Tell me a fun fact about koalas", key=SEARCH, headers=NOCACHE)
    assert r.headers["x-gateway-model"] != cheap
    assert cheap in r.headers["x-gateway-quality-demoted"]
    q = client.get("/admin/quality", headers=ADMIN).json()
    row = next(m for m in q["matrix"] if m["task"] == "simple" and m["model"] == cheap)
    assert row["status"] == "demoted"
    asyncio.run(S.quality.reset())


def test_shadow_evaluation_records_scores(client):
    before = sum(v[0] for v in S.quality.snap.values())
    for i in range(25):  # team-search samples 30% of traffic
        chat(client, f"Give me {i} tips about code review", key=SEARCH, headers=NOCACHE)
    settle()
    after = sum(v[0] for v in S.quality.snap.values())
    assert after > before
    h = client.get("/admin/quality", headers=ADMIN).json()["headline"]
    assert "quality_retained" in h and "eval_spend_usd" in h
    asyncio.run(S.quality.reset())


def test_policy_beats_quality_demotion(client):
    # self-hosted is the ONLY place PII may go for team-research; a quality demotion must not
    # route PII to the cloud
    for _ in range(15):
        asyncio.run(S.quality.record("simple", "llama-3.1-8b", 0.1))
    r = chat(client, "My email is jane@corp.com, what should I do next?", key=RESEARCH, headers=NOCACHE)
    assert r.status_code == 200 and r.headers["x-gateway-model"] == "llama-3.1-8b"
    asyncio.run(S.quality.reset())


# ---------------------------------------------------------------- data residency
def test_pii_goes_only_to_self_hosted(client):
    r = chat(client, "Hi I am Rahul, call me at 650-555-0199 about my claim", key=RESEARCH, headers=NOCACHE)
    assert r.headers["x-gateway-region"] == "local" and "self-hosted" in r.headers["x-gateway-data-route"]
    r = chat(client, "Compare the trade-offs of Postgres and MySQL", key=RESEARCH, headers=NOCACHE)
    assert r.headers["x-gateway-region"] != "local"  # no PII -> best cloud model allowed


def test_unredacted_pii_is_never_cached(client):
    q = "I am Meera, my phone is 415-555-0101. Summarise my options."
    chat(client, q, key=RESEARCH)
    settle()
    r = chat(client, q, key=RESEARCH)
    assert r.headers["x-gateway-cache"] == "off"
    assert not any("415-555-0101" in e.prompt for e in S.cache.store.by_key.values())


def test_region_restriction(client):
    for q in ("hello there", "Write a python function to sort a list", "Analyze the trade-offs of microservices"):
        r = chat(client, q, key=EU, headers=NOCACHE)
        assert r.headers["x-gateway-region"] in ("eu", "local"), r.headers
    r = chat(client, "hi", key=EU, headers=NOCACHE, model="claude-opus-5-5")
    assert r.status_code == 403 and r.json()["error"]["code"] == "data_policy"


def test_pii_block_policy(client):
    client.post("/admin/tenants", headers=ADMIN, json={"id": "bank", "name": "Bank", "pii_policy": "block"})
    key = client.post("/admin/tenants/bank/keys", headers=ADMIN).json()["api_key"]
    r = chat(client, "my card is 4111 1111 1111 1111", key={"Authorization": f"Bearer {key}"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "pii_blocked"


def test_compliance_report_has_no_violations(client):
    settle()
    rep = client.get("/admin/compliance", headers=ADMIN).json()
    assert rep["audited_requests"] > 0 and rep["violations"] == 0
    assert rep["tenants"]["team-research"]["pii_by_region"].get("local", 0) >= 1
    csv_text = client.get("/admin/compliance.csv", headers=ADMIN).text
    assert csv_text.startswith("request_id,") and "team-research" in csv_text


# ---------------------------------------------------------------- cache safety
def test_freshness_classes():
    assert freshness("What is the price of gold today?")[1] == "volatile"
    assert freshness("What is the status of order 1234?")[1] == "transactional"
    assert freshness("How do I reset my password?")[1] == "evergreen"


def test_tag_invalidation(client):
    h = {"x-cache-tags": "doc:refund-policy"}
    chat(client, "What does the refund policy say about digital goods?", headers=h)
    settle()
    r = chat(client, "What does the refund policy say about digital goods?")
    assert r.headers["x-gateway-cache"] == "exact"
    n = client.post("/v1/cache/invalidate", headers=SUPPORT, json={"tags": ["doc:refund-policy"]}).json()["invalidated"]
    assert n >= 1
    r = chat(client, "What does the refund policy say about digital goods?")
    assert r.headers["x-gateway-cache"] == "miss"


def test_bad_feedback_removes_cache_entry_and_tightens_threshold(client):
    chat(client, "How do I export my data to CSV?")
    settle()
    hit = chat(client, "how can I export my data to CSV")
    assert hit.headers["x-gateway-cache"] in ("semantic", "exact")
    settle()
    r = client.post("/v1/feedback", headers=SUPPORT, json={"request_id": hit.headers["x-gateway-request-id"],
                                                           "rating": "bad"})
    assert "removed" in r.json()["action"]
    assert chat(client, "how can I export my data to CSV").headers["x-gateway-cache"] == "miss"
    route = "team-support:simple"
    base = S.cache.threshold
    for _ in range(12):
        asyncio.run(S.safety.record(route, false_hit=True, source="judge"))
    assert S.safety.threshold_for(route, base) > base


def test_feedback_tenant_isolation(client):
    r = chat(client, "hello isolation", headers=NOCACHE)
    settle()
    assert client.post("/v1/feedback", headers=SEARCH, json={"request_id": r.headers["x-gateway-request-id"],
                                                             "rating": "bad"}).status_code == 404


def test_reference_respects_policy():
    pool = [m for m in M.CATALOG.values() if M.region_of(m) in ("eu", "local")]
    assert M.region_of(M.reference_model(pool)) in ("eu", "local")
