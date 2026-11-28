"""Tool / function calling: OpenAI-format passthrough, streaming, agent loops, PII in arguments,
and translation to Anthropic / Gemini native formats."""
import json
import os

os.environ.setdefault("MOCK_LATENCY_SCALE", "0.01")
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OLLAMA_URL", "REDIS_URL", "DATABASE_URL",
          "MOCK_UPSTREAM_URL", "OTEL_EXPORTER_OTLP_ENDPOINT"):
    os.environ.pop(k, None)

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.providers.http_providers import anthropic_tool_choice, anthropic_tools, to_anthropic, to_gemini

H = {"Authorization": "Bearer gw-demo-support"}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                     "required": ["city"]}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email",
                                      "parameters": {"type": "object", "properties": {"to": {"type": "string"}},
                                                     "required": ["to"]}}},
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_tool_call_response_format(client):
    r = client.post("/v1/chat/completions", headers=H, json={
        "model": "auto", "tools": TOOLS, "messages": [{"role": "user", "content": "What is the weather in Paris?"}]})
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    tc = choice["message"]["tool_calls"][0]
    assert tc["type"] == "function" and tc["function"]["name"] == "get_weather" and tc["id"]
    assert "city" in json.loads(tc["function"]["arguments"])
    assert r.headers["x-gateway-task"] == "tool_use"
    assert r.headers["x-gateway-cache"] == "off"   # agent steps are never cached


def test_streaming_tool_call_deltas(client):
    with client.stream("POST", "/v1/chat/completions", headers=H, json={
            "model": "auto", "stream": True, "tools": TOOLS,
            "messages": [{"role": "user", "content": "get weather for Tokyo"}]}) as r:
        events = [json.loads(l[5:]) for l in r.iter_lines() if l.startswith("data:") and "[DONE]" not in l]
    frags = [tc for e in events for tc in (e["choices"][0]["delta"].get("tool_calls") or []) if e["choices"]]
    assert frags[0]["id"] and frags[0]["function"]["name"] == "get_weather"
    args = "".join(f["function"].get("arguments", "") for f in frags)
    assert json.loads(args)["city"]
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_agent_loop_tool_result_to_answer(client):
    first = client.post("/v1/chat/completions", headers=H, json={
        "model": "auto", "tools": TOOLS, "messages": [{"role": "user", "content": "weather in Rome?"}]}).json()
    call = first["choices"][0]["message"]["tool_calls"][0]
    msgs = [{"role": "user", "content": "weather in Rome?"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": '{"temp_c": 21, "sky": "clear"}'}]
    r = client.post("/v1/chat/completions", headers=H, json={"model": "auto", "tools": TOOLS, "messages": msgs})
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "stop" and choice["message"]["content"]


def test_pii_restored_inside_tool_arguments(client):
    r = client.post("/v1/chat/completions", headers=H, json={
        "model": "auto", "tools": TOOLS,
        "messages": [{"role": "user", "content": "send email to anna.k@example.com"}]})
    args = r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert "anna.k@example.com" in args and "<EMAIL_" not in args


def test_anthropic_translation_merges_parallel_tool_results():
    msgs = [{"role": "system", "content": "be brief"},
            {"role": "user", "content": "weather in A and B"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"A"}'}},
                {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"B"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "c2", "content": "rain"}]
    system, out = to_anthropic(msgs)
    assert system == "be brief"
    assert [b["type"] for b in out[1]["content"]] == ["tool_use", "tool_use"]
    assert out[1]["content"][0]["input"] == {"city": "A"}
    assert len(out) == 3 and [b["tool_use_id"] for b in out[2]["content"]] == ["c1", "c2"]  # one user message
    assert anthropic_tools(TOOLS)[0]["input_schema"]["required"] == ["city"]


def test_anthropic_forced_tool_choice_downgraded_where_unsupported():
    forced = {"type": "function", "function": {"name": "get_weather"}}
    assert anthropic_tool_choice(forced, "claude-haiku-5-5") == {"type": "tool", "name": "get_weather"}
    assert anthropic_tool_choice("required", "claude-opus-5-5") == {"type": "auto"}
    assert anthropic_tool_choice("none", "claude-opus-5-5") == {"type": "none"}


def test_gemini_translation_names_function_responses():
    msgs = [{"role": "user", "content": "weather?"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
    _, contents = to_gemini(msgs)
    assert contents[1]["parts"][0]["functionCall"]["name"] == "get_weather"
    assert contents[2]["parts"][0]["functionResponse"]["name"] == "get_weather"
