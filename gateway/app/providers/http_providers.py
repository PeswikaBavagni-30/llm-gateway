"""Real upstream adapters (OpenAI-compatible, Anthropic, Gemini) over one pooled httpx client.

All three support tool calling: OpenAI-format `tools` / `tool_choice` / tool messages
are translated to each provider's native format and tool calls are streamed back as
OpenAI-style `ToolCallDelta`s.
"""
from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator

import httpx

from ..config import settings
from ..models import ModelSpec
from .base import Delta, ProviderError, ToolCallDelta

_client: httpx.AsyncClient | None = None

# Claude models that reject forced tool_choice ("any"/"tool") with a 400.
_NO_FORCED_TOOL_CHOICE = {"claude-opus-5-5", "claude-sonnet-5-5"}


def client() -> httpx.AsyncClient:
    # One pooled client per process: keep-alive avoids a TLS handshake per request.
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.request_timeout_s, connect=5.0),
            limits=httpx.Limits(max_connections=500, max_keepalive_connections=100),
        )
    return _client


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def _sse_data(resp: httpx.Response) -> AsyncIterator[str]:
    async for line in resp.aiter_lines():
        if line.startswith("data:"):
            yield line[5:].strip()


async def _raise_for(resp: httpx.Response, provider: str) -> None:
    if resp.status_code >= 400:
        body = (await resp.aread()).decode(errors="replace")[:300]
        raise ProviderError(provider, resp.status_code, body)


def _args_obj(arguments: str | dict | None) -> dict:
    if isinstance(arguments, dict):
        return arguments
    try:
        return json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {"_raw": arguments}


# ---------------------------------------------------------------- OpenAI-compatible
class OpenAICompatible:
    """OpenAI, and anything speaking its API (Ollama /v1, vLLM, ...)."""

    is_mock = False

    def __init__(self, name: str, base_url: str, api_key: str):
        self.name, self.base_url, self.api_key = name, base_url.rstrip("/"), api_key

    async def stream(self, spec: ModelSpec, messages: list[dict], params: dict) -> AsyncIterator[Delta]:
        body = {"model": spec.upstream, "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}}
        for k in ("temperature", "top_p", "max_tokens", "stop", "tools", "tool_choice", "parallel_tool_calls"):
            if params.get(k) is not None:
                body[k] = params[k]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with client().stream("POST", f"{self.base_url}/chat/completions", json=body, headers=headers) as r:
                await _raise_for(r, self.name)
                async for data in _sse_data(r):
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("usage"):
                        u = ev["usage"]
                        yield Delta(input_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens"))
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        tcs = [ToolCallDelta(index=tc.get("index", 0), id=tc.get("id"),
                                             name=(tc.get("function") or {}).get("name"),
                                             arguments=(tc.get("function") or {}).get("arguments") or "")
                               for tc in d.get("tool_calls") or []]
                        yield Delta(text=d.get("content") or "", finish_reason=ch.get("finish_reason"),
                                    tool_calls=tcs or None)
        except httpx.HTTPError as e:
            raise ProviderError(self.name, None, repr(e)) from e


# ---------------------------------------------------------------- Anthropic
def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI chat messages -> (system, Anthropic messages). Consecutive tool results are
    merged into ONE user message, as the Messages API expects for parallel tool calls."""
    system = "\n\n".join(m.get("content") or "" for m in messages if m["role"] == "system")
    out: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            continue
        if role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""),
                     "content": m.get("content") or ""}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                    and all(b.get("type") == "tool_result" for b in out[-1]["content"]):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue
        if role == "assistant" and m.get("tool_calls"):
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                blocks.append({"type": "tool_use", "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:20]}",
                               "name": fn.get("name"), "input": _args_obj(fn.get("arguments"))})
            out.append({"role": "assistant", "content": blocks})
            continue
        out.append({"role": "assistant" if role == "assistant" else "user", "content": m.get("content") or ""})
    return system, out


def anthropic_tools(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    return [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
             "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
            for t in tools if t.get("type", "function") == "function"]


def anthropic_tool_choice(choice, model: str) -> dict | None:
    if choice is None or choice == "auto":
        return {"type": "auto"} if choice else None
    if choice == "none":
        return {"type": "none"}
    forced = {"type": "any"} if choice == "required" else \
        {"type": "tool", "name": (choice.get("function") or {}).get("name")} if isinstance(choice, dict) else None
    if forced and model in _NO_FORCED_TOOL_CHOICE:
        return {"type": "auto"}  # these models 400 on forced tool use; steer via the prompt instead
    return forced


class Anthropic:
    is_mock = False
    name = "anthropic"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def stream(self, spec: ModelSpec, messages: list[dict], params: dict) -> AsyncIterator[Delta]:
        system, msgs = to_anthropic(messages)
        # Current Claude models reject sampling params (temperature/top_p), so they are not forwarded.
        body: dict = {"model": spec.upstream, "messages": msgs, "stream": True,
                      "max_tokens": params.get("max_tokens") or 16000}
        if system:
            body["system"] = system
        if params.get("stop"):
            body["stop_sequences"] = params["stop"] if isinstance(params["stop"], list) else [params["stop"]]
        if tools := anthropic_tools(params.get("tools")):
            body["tools"] = tools
            if tc := anthropic_tool_choice(params.get("tool_choice"), spec.upstream):
                body["tool_choice"] = tc
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        tool_index: dict[int, int] = {}  # anthropic content-block index -> OpenAI tool_call index
        try:
            async with client().stream("POST", "https://api.anthropic.com/v1/messages", json=body, headers=headers) as r:
                await _raise_for(r, self.name)
                async for data in _sse_data(r):
                    ev = json.loads(data)
                    t = ev.get("type")
                    if t == "message_start":
                        yield Delta(input_tokens=ev["message"]["usage"].get("input_tokens"))
                    elif t == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                        cb = ev["content_block"]
                        tool_index[ev["index"]] = len(tool_index)
                        yield Delta(tool_calls=[ToolCallDelta(tool_index[ev["index"]], cb["id"], cb["name"], "")])
                    elif t == "content_block_delta":
                        d = ev["delta"]
                        if d.get("type") == "text_delta":
                            yield Delta(text=d["text"])
                        elif d.get("type") == "input_json_delta" and ev["index"] in tool_index:
                            yield Delta(tool_calls=[ToolCallDelta(tool_index[ev["index"]],
                                                                  arguments=d.get("partial_json", ""))])
                    elif t == "message_delta":
                        stop = ev["delta"].get("stop_reason")
                        fr = {"max_tokens": "length", "tool_use": "tool_calls"}.get(stop, "stop")
                        yield Delta(output_tokens=ev.get("usage", {}).get("output_tokens"), finish_reason=fr)
                    elif t == "error":
                        raise ProviderError(self.name, 529, json.dumps(ev.get("error")))
        except httpx.HTTPError as e:
            raise ProviderError(self.name, None, repr(e)) from e


# ---------------------------------------------------------------- Gemini
def to_gemini(messages: list[dict]) -> tuple[str, list[dict]]:
    system = "\n\n".join(m.get("content") or "" for m in messages if m["role"] == "system")
    names = {tc.get("id"): (tc.get("function") or {}).get("name")
             for m in messages for tc in (m.get("tool_calls") or [])}
    contents = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "tool":
            part = {"functionResponse": {"name": names.get(m.get("tool_call_id"), "tool"),
                                         "response": {"content": m.get("content") or ""}}}
            if contents and contents[-1]["role"] == "user" and "functionResponse" in contents[-1]["parts"][0]:
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
        elif m["role"] == "assistant":
            parts = [{"text": m["content"]}] if m.get("content") else []
            parts += [{"functionCall": {"name": (tc.get("function") or {}).get("name"),
                                        "args": _args_obj((tc.get("function") or {}).get("arguments"))}}
                      for tc in m.get("tool_calls") or []]
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
        else:
            contents.append({"role": "user", "parts": [{"text": m.get("content") or ""}]})
    return system, contents


class Gemini:
    is_mock = False
    name = "gemini"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def stream(self, spec: ModelSpec, messages: list[dict], params: dict) -> AsyncIterator[Delta]:
        system, contents = to_gemini(messages)
        body: dict = {"contents": contents, "generationConfig": {}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if params.get("temperature") is not None:
            body["generationConfig"]["temperature"] = params["temperature"]
        if params.get("max_tokens"):
            body["generationConfig"]["maxOutputTokens"] = params["max_tokens"]
        if params.get("tools"):
            body["tools"] = [{"functionDeclarations": [
                {"name": t["function"]["name"], "description": t["function"].get("description", ""),
                 "parameters": t["function"].get("parameters") or {"type": "object", "properties": {}}}
                for t in params["tools"]]}]
            mode = {"none": "NONE", "required": "ANY"}.get(params.get("tool_choice") or "", "AUTO")
            body["toolConfig"] = {"functionCallingConfig": {"mode": mode}}
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/{spec.upstream}"
               f":streamGenerateContent?alt=sse")
        n_calls = 0
        try:
            async with client().stream("POST", url, json=body, headers={"x-goog-api-key": self.api_key}) as r:
                await _raise_for(r, self.name)
                async for data in _sse_data(r):
                    ev = json.loads(data)
                    for c in ev.get("candidates") or []:
                        parts = (c.get("content") or {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts)
                        calls = []
                        for p in parts:
                            if fc := p.get("functionCall"):  # Gemini sends whole calls, not fragments
                                calls.append(ToolCallDelta(n_calls, f"call_{uuid.uuid4().hex[:24]}", fc.get("name"),
                                                           json.dumps(fc.get("args") or {})))
                                n_calls += 1
                        fr = ("tool_calls" if n_calls else "stop") if c.get("finishReason") else None
                        yield Delta(text=text, finish_reason=fr, tool_calls=calls or None)
                    if u := ev.get("usageMetadata"):
                        yield Delta(input_tokens=u.get("promptTokenCount"), output_tokens=u.get("candidatesTokenCount"))
        except httpx.HTTPError as e:
            raise ProviderError(self.name, None, repr(e)) from e
