"""Mock provider: realistic TTFT, token rate, injectable failures and tool calling.

Lets you demo routing, fallback, caching and agent loops, and load-test the
gateway at zero cost. Gateway overhead is measured separately from upstream
time, so overhead numbers measured against mocks carry over to real traffic.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import uuid
from collections.abc import AsyncIterator

from ..config import settings
from ..models import ModelSpec
from ..tokens import count_messages, count_text
from .base import Delta, ProviderError, ToolCallDelta

_FILLER = ("Here is a concise answer based on the request. The key idea is to break the problem into "
           "smaller parts, address each one, and verify the result. In practice this means checking "
           "assumptions, measuring outcomes, and iterating until the solution is reliable.").split()


def fake_args(schema: dict, prompt: str) -> dict:
    """Plausible arguments for a JSON schema (required properties only)."""
    props = (schema or {}).get("properties", {})
    out = {}
    for name in (schema or {}).get("required", list(props)[:1]):
        t = (props.get(name) or {}).get("type", "string")
        enum = (props.get(name) or {}).get("enum")
        out[name] = enum[0] if enum else {"integer": 1, "number": 1.0, "boolean": True,
                                          "array": [], "object": {}}.get(t, prompt[:40] or "value")
    return out


class MockProvider:
    is_mock = True

    def __init__(self, name: str):
        self.name = name
        self.forced_down = False  # toggled from the admin API to demo failover

    async def stream(self, spec: ModelSpec, messages: list[dict], params: dict) -> AsyncIterator[Delta]:
        scale = settings.mock_latency_scale
        await asyncio.sleep(spec.ttft_ms / 1000 * scale * random.uniform(0.7, 1.3))
        if self.forced_down or random.random() < settings.mock_failure_rate:
            raise ProviderError(self.name, random.choice([429, 500, 503]), "mock injected failure")
        prompt = (messages[-1].get("content") or "") if messages else ""
        tools = params.get("tools") or []
        if tools and messages and messages[-1]["role"] != "tool" and params.get("tool_choice") != "none":
            # agent step: call the first tool whose name appears in the prompt, else the first tool
            fn = next((t["function"] for t in tools if t["function"]["name"].replace("_", " ") in prompt.lower()),
                      tools[0]["function"])
            args = json.dumps(fake_args(fn.get("parameters") or {}, prompt))
            yield Delta(tool_calls=[ToolCallDelta(0, f"call_{uuid.uuid4().hex[:24]}", fn["name"], "")])
            for i in range(0, len(args), 8):  # stream arguments in fragments like real providers do
                yield Delta(tool_calls=[ToolCallDelta(0, arguments=args[i:i + 8])])
            yield Delta(input_tokens=count_messages(messages), output_tokens=count_text(args) + 10,
                        finish_reason="tool_calls")
            return
        rng = random.Random(int(hashlib.md5(prompt.encode()).hexdigest()[:8], 16))
        n = min(params.get("max_tokens") or 120, rng.randint(40, 120))
        words = [f"[{spec.name}]"] + [rng.choice(_FILLER) for _ in range(n)]
        delay = 4 / spec.tok_per_s * scale
        out = []
        for i in range(0, len(words), 4):
            chunk = " ".join(words[i:i + 4]) + " "
            out.append(chunk)
            yield Delta(text=chunk)
            await asyncio.sleep(delay)
        yield Delta(input_tokens=count_messages(messages), output_tokens=count_text("".join(out)),
                    finish_reason="stop")
