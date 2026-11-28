import json
import os
import time

os.environ.setdefault("MOCK_LATENCY_SCALE", "0.01")
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OLLAMA_URL", "REDIS_URL", "DATABASE_URL",
          "MOCK_UPSTREAM_URL", "OTEL_EXPORTER_OTLP_ENDPOINT"):
    os.environ.pop(k, None)

import pytest
from fastapi.testclient import TestClient

from app.cache import HashEmbedder
from app.main import S, app
from app.pii import Redactor, StreamRestorer
from app.router import classify

H = {"Authorization": "Bearer gw-demo-support"}
ADMIN = {"x-admin-token": "admin-dev"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def chat(c, content, stream=False, key=H, **kw):
    return c.post("/v1/chat/completions", headers={**key, **kw.pop("headers", {})},
                  json={"model": kw.pop("model", "auto"), "messages": [{"role": "user", "content": content}],
                        "stream": stream, **kw})


def test_auth_required(client):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"


def test_openai_compatible_response(client):
    r = chat(client, "What is the capital of France?", headers={"x-gateway-cache": "off"})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"]
    assert body["usage"]["total_tokens"] > 0
    assert r.headers["x-gateway-task"] == "simple"
    assert float(r.headers["x-gateway-overhead-ms"]) < 50


def test_streaming_sse(client):
    with client.stream("POST", "/v1/chat/completions", headers=H,
                       json={"model": "auto", "stream": True, "stream_options": {"include_usage": True},
                             "messages": [{"role": "user", "content": "Tell me about streaming"}]}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(l[5:]) for l in lines[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text.strip()
    assert chunks[-1]["usage"]["completion_tokens"] > 0


def test_semantic_cache_hit(client):
    r1 = chat(client, "How do I reset my password?")
    assert r1.headers["x-gateway-cache"] == "miss"
    time.sleep(0.2)  # cache fill happens off the hot path
    r2 = chat(client, "how can I reset my password")
    assert r2.headers["x-gateway-cache"] in ("semantic", "exact")
    assert r2.json()["choices"][0]["message"]["content"] == r1.json()["choices"][0]["message"]["content"]


def test_different_question_misses(client):
    chat(client, "What is your refund policy?")
    time.sleep(0.2)
    r = chat(client, "How do I delete my account permanently?")
    assert r.headers["x-gateway-cache"] == "miss"


def test_routing_by_task(client):
    assert classify([{"role": "user", "content": "Write a python function to sort"}]) == "code"
    assert classify([{"role": "user", "content": "Compare the trade-offs of A and B"}]) == "reasoning"
    r = chat(client, "Compare trade-offs of Postgres vs Mongo step by step", headers={"x-gateway-cache": "off"})
    from app.models import get
    assert get(r.headers["x-gateway-model"]).tier == "large"


def test_explicit_model_and_unknown(client):
    r = chat(client, "hello", model="gpt-5-mini", headers={"x-gateway-cache": "off"})
    assert r.headers["x-gateway-model"] == "gpt-5-mini"
    assert chat(client, "hello", model="nope").status_code == 404


def test_pii_redaction_roundtrip():
    rd = Redactor()
    out = rd.redact("my name is Priya Sharma, mail priya@x.com or 415-555-0134")
    assert "priya@x.com" not in out and "415-555-0134" not in out and "Priya" not in out
    sr = StreamRestorer(rd)
    pieces = ["Contact <EMA", "IL_1> or <PHO", "NE_1> soon"]
    assert "".join(sr.feed(p) for p in pieces) + sr.flush() == "Contact priya@x.com or 415-555-0134 soon"


def test_pii_never_reaches_provider(client, monkeypatch):
    seen = {}
    prov = S.providers["anthropic"]
    orig = prov.stream

    async def spy(spec, messages, params):
        seen["m"] = messages
        async for d in orig(spec, messages, params):
            yield d
    for p in S.providers.values():
        monkeypatch.setattr(p, "stream", spy)
    chat(client, "my email is secret.person@corp.com", headers={"x-gateway-cache": "off"})
    assert "secret.person@corp.com" not in json.dumps(seen["m"])


def test_fallback_when_provider_down(client):
    r = chat(client, "hello there", model="claude-haiku-5-5", headers={"x-gateway-cache": "off"})
    assert r.headers["x-gateway-provider"] == "anthropic"
    client.post("/admin/providers/anthropic/toggle", headers=ADMIN)
    try:
        r = chat(client, "hello there again", model="claude-haiku-5-5", headers={"x-gateway-cache": "off"})
        assert r.status_code == 200
        assert r.headers["x-gateway-provider"] != "anthropic"
        assert int(r.headers["x-gateway-fallbacks"]) >= 1
    finally:
        client.post("/admin/providers/anthropic/toggle", headers=ADMIN)
        S.breaker.h.clear()


def test_rate_limit_and_budget(client):
    r = client.post("/admin/tenants", headers=ADMIN, json={"id": "tiny", "name": "Tiny", "rpm": 2,
                                                            "monthly_budget_usd": 0.0000001})
    key = {"Authorization": f"Bearer {r.json()['api_key']}"}
    assert chat(client, "a", key=key, headers={"x-gateway-cache": "off"}).status_code == 200
    time.sleep(0.2)
    assert chat(client, "b", key=key).status_code == 402   # budget spent by first call
    client.put("/admin/tenants/tiny", headers=ADMIN, json={"id": "tiny", "name": "Tiny", "rpm": 2,
                                                           "monthly_budget_usd": 100})
    codes = [chat(client, f"q{i}", key=key, headers={"x-gateway-cache": "off"}).status_code for i in range(3)]
    assert 429 in codes


def test_admin_overview(client):
    o = client.get("/admin/overview", headers=ADMIN).json()
    assert o["totals"]["requests"] > 0 and "p99" in o["overhead_ms"]
    assert client.get("/admin/overview").status_code == 401


def test_embedder_similarity():
    e = HashEmbedder()
    a, b, c = (e.embed(t) for t in ("How do I reset my password?", "how can I reset my password",
                                    "What is the refund policy?"))
    assert float(a @ b) > 0.9 > float(a @ c)


def test_entity_guard_blocks_false_hits(client):
    chat(client, "What is the status of order 12345?")
    time.sleep(0.2)
    r = chat(client, "What is the status of order 67890?")
    assert r.headers["x-gateway-cache"] == "miss"   # lexically identical, different entity
    r = chat(client, "what is the status of order 12345")
    assert r.headers["x-gateway-cache"] in ("exact", "semantic")
