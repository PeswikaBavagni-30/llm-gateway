"""Standalone OpenAI-compatible mock upstream for load tests.

Runs in its own process, so the gateway does real HTTP proxying and its overhead
is measured honestly. Latency per model comes from the gateway catalog priors.

    python -m uvicorn mock_upstream:app --port 9000 --app-dir loadtest
    MOCK_UPSTREAM_URL=http://localhost:9000/v1 uvicorn app.main:app ...
"""
import asyncio
import json
import os
import random
import sys

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gateway"))
sys.path.insert(0, os.path.dirname(__file__))
from app.models import CATALOG  # noqa: E402

SCALE = float(os.getenv("MOCK_LATENCY_SCALE", "1.0"))
FAIL = float(os.getenv("MOCK_FAILURE_RATE", "0.0"))
WORDS = "the gateway routes each request to the cheapest model that can handle the task well".split()
app = FastAPI()


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    spec = next((m for m in CATALOG.values() if m.upstream == body["model"]), None)
    ttft, tps = (spec.ttft_ms, spec.tok_per_s) if spec else (500, 100)
    await asyncio.sleep(ttft / 1000 * SCALE * random.uniform(0.7, 1.3))
    if random.random() < FAIL:
        return JSONResponse({"error": {"message": "mock overloaded"}}, status_code=random.choice([429, 503]))
    n = random.randint(40, 120)
    prompt_tokens = sum(len(m.get("content", "")) // 4 + 4 for m in body["messages"])

    def sse(obj: dict) -> str:
        return "data: " + json.dumps(obj) + "\n\n"

    async def gen():
        for _ in range(0, n, 4):
            chunk = " ".join(random.choice(WORDS) for _ in range(4)) + " "
            yield sse({"choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]})
            await asyncio.sleep(4 / tps * SCALE)
        yield sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        yield sse({"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n}})
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
