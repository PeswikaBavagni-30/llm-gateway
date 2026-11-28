"""OpenAI-compatible LLM gateway.

Request pipeline (POST /v1/chat/completions):
  auth -> rate limit + budget -> workflow guard (agent budget / loop / kill switch)
       -> PII detect/redact -> data-residency policy -> quality-aware route
       -> cache lookup (per-route adaptive threshold)
       -> upstream (fallback chain + circuit breaker) -> stream back (PII restored)
       -> async: cost accounting, workflow cost, cache fill, shadow quality evaluation
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import random
import time
from types import SimpleNamespace
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict

from . import models as M
from . import telemetry as T
from .breaker import CircuitBreaker
from . import policy as P
from .cache import MemoryVectorStore, PgVectorStore, SemanticCache, scope_key
from .config import settings
from .kv import MemoryKV, RedisKV
from .limits import MemoryLimiter, RedisLimiter
from .quality import CacheSafety, Judge, QualityStore, probe_demoted, shadow_evaluate, verify_cache_hit
from .workflows import WorkflowTracker, prompt_hash
from .pii import Redactor, StreamRestorer
from .providers.base import Delta, ProviderError
from .providers.http_providers import close_client
from .providers.registry import build as build_providers
from .router import Router
from .stats import overview
from .store import MemoryStore, PostgresStore, Tenant, UsageRecord, new_id, pg_overview
from .tokens import count_messages, count_text


class State:
    store = None
    limiter = None
    local_limiter = None
    cache: SemanticCache | None = None
    providers: dict = {}
    breaker = CircuitBreaker()
    router: Router | None = None
    kv = None
    quality: QualityStore | None = None
    safety: CacheSafety | None = None
    judge: Judge | None = None
    workflows: WorkflowTracker | None = None
    tasks: set = set()
    backends: dict = {}


S = State()

DEMO_TENANTS = [
    # cost-first; heavy shadow sampling so the quality loop is visible quickly
    (Tenant("team-search", "Search Team", rpm=1200, tpm=400_000, monthly_budget_usd=250, routing_policy="cost",
            shadow_rate=0.3, quality_floor=0.95), "gw-demo-search"),
    (Tenant("team-support", "Support Bot", rpm=600, tpm=200_000, monthly_budget_usd=100, routing_policy="balanced",
            shadow_rate=0.1), "gw-demo-support"),
    # regulated team: raw PII allowed, but ONLY on self-hosted models
    (Tenant("team-research", "Research Lab", rpm=600, tpm=500_000, monthly_budget_usd=500, routing_policy="quality",
            pii_redaction=False, pii_policy="self_hosted"), "gw-demo-research"),
    # EU data-residency team
    (Tenant("team-eu", "EU Customer Care", rpm=600, tpm=200_000, monthly_budget_usd=100, routing_policy="balanced",
            allowed_regions=["eu", "local"]), "gw-demo-eu"),
]


_started = asyncio.Lock()


async def _startup() -> None:
    """Idempotent startup. Runs from the ASGI lifespan, or lazily on the first request on
    serverless platforms that don't deliver lifespan events."""
    async with _started:
        if S.store is not None:
            return
        await _init()


async def _init() -> None:
    pool = wpool = None
    if settings.database_url:
        import asyncpg
        # Separate pools: hot-path reads can never be starved by background writes.
        pool = await asyncpg.create_pool(settings.database_url, min_size=4, max_size=20)

        async def _async_commit(conn):
            await conn.execute("SET synchronous_commit TO off")  # cache/log writes are best-effort
        wpool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=4, init=_async_commit)
        S.store, vstore = PostgresStore(pool, wpool), PgVectorStore(pool, wpool)
        S.backends["db"] = "postgres+pgvector"
    else:
        S.store, vstore = MemoryStore(), MemoryVectorStore()
        S.backends["db"] = "memory"
    await S.store.init()
    if settings.redis_url:
        import redis.asyncio as aioredis
        rds = aioredis.from_url(settings.redis_url)
        S.limiter, S.kv = RedisLimiter(rds), RedisKV(rds)
        S.backends["limits"] = "redis"
    else:
        S.limiter, S.kv = MemoryLimiter(), MemoryKV()
        S.backends["limits"] = "memory"
    S.local_limiter = S.limiter if isinstance(S.limiter, MemoryLimiter) else MemoryLimiter()
    S.cache = SemanticCache(vstore)
    S.providers = build_providers()
    S.router = Router(S.breaker, S.providers)
    S.quality, S.safety = QualityStore(S.kv), CacheSafety(S.kv, S.cache.threshold)
    S.judge, S.workflows = Judge(S.providers), WorkflowTracker(S.kv)
    S.backends["judge"] = f"{S.judge.spec.name} ({'simulated' if S.judge.simulated else 'live'})"
    if settings.seed_demo_tenants:
        for t, key in DEMO_TENANTS:
            if await S.store.get_tenant(t.id):
                await S.store.update_tenant(t)  # demo tenants are config-managed: keep them in sync
            else:
                await S.store.create_tenant(t)
            await S.store.create_key(t.id, key)
    S.backends["pools"] = (pool, wpool)
    S.backends["mode"] = "serverless" if settings.serverless else "server"
    if not settings.serverless:  # long-lived loops only make sense in a long-lived process
        S.background = [asyncio.create_task(T.loop_lag_monitor()), asyncio.create_task(_sync_snapshots())]


@asynccontextmanager
async def lifespan(app: FastAPI):
    await _startup()
    yield
    for t in getattr(S, "background", []):
        t.cancel()
    if hasattr(S.store, "flush"):
        await S.store.flush()
    await close_client()
    for p in S.backends.pop("pools", (None, None)):
        if p:
            await p.close()


app = FastAPI(title="LLM Gateway", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def _ensure_started(request: Request, call_next):
    if S.store is None:
        await _startup()
    return await call_next(request)


async def _settle() -> None:
    """Serverless: the platform may freeze the function as soon as the response is sent, so
    finish accounting / cache fill / evaluation first. No-op on a normal server."""
    if not settings.serverless:
        return
    for _ in range(5):  # tasks may spawn tasks (e.g. persist -> flush)
        pending = [t for t in S.tasks if not t.done()]
        if not pending:
            break
        await asyncio.gather(*pending, return_exceptions=True)
    if hasattr(S.store, "flush"):
        await S.store.flush()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["*"])


# ---------------------------------------------------------------- helpers
class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "auto"
    messages: list[dict]
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    stream_options: dict | None = None
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool | None = None


def oai_error(status: int, message: str, etype: str, code: str | None = None, headers: dict | None = None):
    return JSONResponse({"error": {"message": message, "type": etype, "code": code}}, status_code=status,
                        headers=headers)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


def _spawn(coro) -> None:
    t = asyncio.create_task(coro)
    S.tasks.add(t)
    t.add_done_callback(S.tasks.discard)


async def authenticate(authorization: str | None) -> Tenant:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer API key")
    t = await S.store.tenant_for_key(authorization[7:].strip())
    if not t:
        raise HTTPException(401, "Invalid API key")
    return t


def require_admin(token: str | None) -> None:
    if token != settings.admin_token:
        raise HTTPException(401, "Invalid admin token")


@app.exception_handler(HTTPException)
async def _http_exc(_: Request, exc: HTTPException):
    etype = {401: "authentication_error", 404: "not_found_error", 429: "rate_limit_error",
             402: "insufficient_quota"}.get(exc.status_code, "invalid_request_error")
    return oai_error(exc.status_code, str(exc.detail), etype, headers=getattr(exc, "headers", None))


# ---------------------------------------------------------------- core endpoint
class Ctx:
    """Everything known about one in-flight request."""

    def __init__(self, tenant: Tenant, req: ChatRequest, tr: T.Trace):
        self.id = new_id()
        self.tenant, self.req, self.tr = tenant, req, tr
        self.created = int(time.time())
        self.redactor = Redactor()
        self.messages: list[dict] = []
        self.chain: list[M.ModelSpec] = []
        self.policy_pool: list[M.ModelSpec] = list(M.CATALOG.values())
        self.task = "simple"
        self.spec: M.ModelSpec | None = None
        self.cache = "off"
        self.cache_key = ""
        self.cache_route = ""
        self.similarity = 0.0
        self.ttft_ms = 0.0
        self.fallbacks = 0
        self.in_tok: int | None = None
        self.out_tok: int | None = None
        self.text_parts: list[str] = []
        self.finish = "stop"
        self.proc_s = 0.0      # gateway processing time after the upstream call started
        self.pre_ms = 0.0      # gateway time before the upstream call
        self.pii_found = 0
        self.data_route = ""
        self.skipped: list[str] = []
        self.wf_id = ""
        self.wf_name = ""
        self.degraded = ""
        self.shadow = False
        self.has_tools = bool(req.tools)
        self.tool_calls: dict[int, dict] = {}   # index -> {id, name, args: [fragments], r: StreamRestorer}
        self.params = {"temperature": req.temperature, "top_p": req.top_p,
                       "max_tokens": req.max_tokens or req.max_completion_tokens, "stop": req.stop,
                       "tools": req.tools, "tool_choice": req.tool_choice,
                       "parallel_tool_calls": req.parallel_tool_calls}


def _num(v: str | None, cast=float):
    try:
        return cast(v) if v not in (None, "") else None
    except ValueError:
        return None


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: str | None = Header(None),
                           x_gateway_cache: str | None = Header(None),
                           x_cache_tags: str | None = Header(None),
                           x_workflow_id: str | None = Header(None),
                           x_workflow_name: str | None = Header(None),
                           x_workflow_budget_usd: str | None = Header(None),
                           x_workflow_max_calls: str | None = Header(None)):
    raw = await request.body()  # network upload time is the client's, not gateway overhead
    tr = T.Trace()
    with tr.span("auth"):
        tenant = await authenticate(authorization)
    try:
        req = ChatRequest.model_validate_json(raw)
    except Exception as e:
        return oai_error(400, f"Invalid request body: {e}", "invalid_request_error")
    if not req.messages:
        return oai_error(400, "messages must not be empty", "invalid_request_error")
    ctx = Ctx(tenant, req, tr)
    messages = [_norm_message(m) for m in req.messages]
    est_tokens = count_messages(messages) + (ctx.params["max_tokens"] or 400)

    with tr.span("rate_limit"):
        lim = await _check_limits(tenant, est_tokens)
    if not lim.ok:
        if lim.reason == "budget":
            return oai_error(402, f"Monthly budget of ${tenant.monthly_budget_usd:.2f} exhausted for {tenant.id}",
                             "insufficient_quota", "budget_exceeded")
        return oai_error(429, f"Rate limit exceeded ({lim.reason})", "rate_limit_error", lim.reason,
                         headers={"retry-after": str(max(1, round(lim.retry_after_s)))})

    # ---- agent / workflow guard
    routing_policy = tenant.routing_policy
    if x_workflow_id:
        ctx.wf_id, ctx.wf_name = x_workflow_id[:128], (x_workflow_name or "")[:64]
        with tr.span("workflow_guard"):
            d = await S.workflows.check(wf_id=ctx.wf_id, tenant=tenant.id, name=ctx.wf_name,
                                        budget=_num(x_workflow_budget_usd), max_calls=_num(x_workflow_max_calls, int),
                                        phash=prompt_hash(messages[-1]["content"]))
        if not d.ok:
            T.WORKFLOW_BLOCKED.labels(d.reason).inc()
            status = 402 if d.reason == "budget" else 403 if d.reason == "forbidden" else 429
            msg = {"budget": "workflow budget exhausted", "max_calls": "workflow call limit reached",
                   "loop": "workflow stopped: the same prompt repeated (agent loop detected)",
                   "manual": "workflow was killed by an operator", "forbidden": "workflow belongs to another tenant"}
            return oai_error(status, msg.get(d.reason, f"workflow stopped ({d.reason})"), "workflow_error",
                             f"workflow_{d.reason}")
        if d.degrade:
            routing_policy, ctx.degraded = "cost", "workflow-budget"

    # ---- PII: detect always (policy needs it), redact when the tenant asks for it
    with tr.span("pii"):
        if tenant.pii_redaction:
            messages = ctx.redactor.redact_messages(messages)
            ctx.pii_found = ctx.redactor.found
        else:
            probe = Redactor()
            probe.redact_messages(messages)
            ctx.pii_found = probe.found
        if ctx.pii_found:
            T.PII.labels(tenant.id).inc(ctx.pii_found)
    ctx.messages = messages

    # ---- data residency (hard constraint)
    pd = P.decide(tenant, ctx.pii_found)
    ctx.data_route = pd.note
    if pd.blocked:
        _finalize(ctx, status=422, error="pii blocked by policy")
        return oai_error(422, "Request contains personal data and this tenant's policy blocks PII.",
                         "invalid_request_error", "pii_blocked")
    if pd.allowed is not None:
        ctx.policy_pool = [m for m in M.CATALOG.values() if m.name in pd.allowed]

    with tr.span("route"):
        try:
            ctx.chain, ctx.task, ctx.skipped = S.router.route(
                req.model, messages, routing_policy, tenant.allowed_models, hard_allowed=pd.allowed,
                has_tools=ctx.has_tools,
                is_demoted=lambda task, model: S.quality.demoted(task, model, tenant.quality_floor))
        except KeyError:
            return oai_error(404, f"Unknown model '{req.model}'. See GET /v1/models.", "not_found_error",
                             "model_not_found")
        except PermissionError as e:
            return oai_error(403, str(e), "permission_error", "data_policy")

    cache_on = (settings.cache_enabled and tenant.cache_enabled and (x_gateway_cache or "").lower() != "off"
                and (req.temperature is None or req.temperature <= 0.5)
                # never persist raw personal data: unredacted PII prompts bypass the cache entirely
                and not (ctx.pii_found and not tenant.pii_redaction)
                # tool calls are actions, not answers: never cache agent steps
                and not ctx.has_tools and not any(m["role"] == "tool" for m in messages))
    scope = scope_key(tenant.id, ctx.chain[0].tier, messages)
    prompt = messages[-1]["content"]
    ctx.cache_route = f"{tenant.id}:{ctx.task}"
    tags = tuple(t.strip() for t in (x_cache_tags or "").split(",") if t.strip())
    vec = None
    if cache_on:
        with tr.span("cache_lookup"):
            try:
                hit, vec = await asyncio.wait_for(
                    S.cache.lookup(scope, prompt, S.safety.threshold_for(ctx.cache_route, S.cache.threshold)),
                    settings.cache_budget_ms / 1000)
            except TimeoutError:  # slow vector store => treat as a miss, never add latency
                hit, vec = None, None
                T.CACHE_TIMEOUTS.inc()
        if hit:
            resp = _serve_cache_hit(ctx, hit)
            if not req.stream:
                await _settle()
            return resp
        ctx.cache = "miss"
    ctx.pre_ms = tr.now_ms()

    try:
        first, gen, t_up = await _start_upstream(ctx)
    except ProviderError as e:
        _finalize(ctx, status=502, error=str(e))
        return oai_error(502, f"All providers failed: {e}", "upstream_error", "all_providers_failed")

    headers = _headers(ctx)
    store_args = (scope, prompt, vec, tags) if cache_on else None
    if req.stream:
        return StreamingResponse(_stream_body(ctx, first, gen, t_up, store_args), media_type="text/event-stream",
                                 headers={**headers, "cache-control": "no-cache", "x-accel-buffering": "no"})

    restorer = StreamRestorer(ctx.redactor)
    async for d in _drain(ctx, first, gen, t_up):
        if d.text:
            ctx.text_parts.append(restorer.feed(d.text))
        if d.tool_calls:
            _absorb_tools(ctx, d.tool_calls)
    ctx.text_parts.append(restorer.flush())
    _flush_tools(ctx)
    _finalize(ctx, status=200, store_args=store_args)
    headers["x-gateway-overhead-ms"] = f"{ctx.pre_ms + ctx.proc_s * 1000:.2f}"
    await _settle()
    return JSONResponse(_completion_body(ctx, "".join(ctx.text_parts)), headers=headers)


def _headers(ctx: Ctx, provider: str | None = None) -> dict:
    h = {"x-gateway-request-id": ctx.id, "x-gateway-model": ctx.spec.name,
         "x-gateway-provider": provider or ctx.spec.provider, "x-gateway-cache": ctx.cache,
         "x-gateway-task": ctx.task, "x-gateway-fallbacks": str(ctx.fallbacks),
         "x-gateway-overhead-ms": f"{ctx.pre_ms:.2f}", "x-gateway-region": M.region_of(ctx.spec),
         "x-gateway-data-route": ctx.data_route}
    if ctx.skipped:
        h["x-gateway-quality-demoted"] = ",".join(ctx.skipped)
    if ctx.degraded:
        h["x-gateway-degraded"] = ctx.degraded
    if ctx.wf_id:
        h["x-gateway-workflow-id"] = ctx.wf_id
    return h


async def _check_limits(tenant: Tenant, est_tokens: int):
    """Shared (Redis) limits within a latency budget; on timeout or Redis failure degrade to a
    per-worker local limiter instead of blocking or failing the request."""
    args = (tenant.id, tenant.rpm, tenant.tpm, tenant.monthly_budget_usd, est_tokens)
    if S.limiter is S.local_limiter:
        return await S.limiter.check(*args)
    try:
        return await asyncio.wait_for(S.limiter.check(*args), settings.limiter_budget_ms / 1000)
    except Exception:
        T.LIMITER_DEGRADED.inc()
        return await S.local_limiter.check(*args)


async def _start_upstream(ctx: Ctx):
    """Try each model in the chain until one produces its first chunk (failures before
    the first token are invisible to the client)."""
    last: ProviderError | None = None
    for spec in ctx.chain:
        if not S.breaker.allow(spec.provider):
            continue
        prov = S.providers[spec.provider]
        t0 = time.perf_counter()
        gen = prov.stream(spec, ctx.messages, ctx.params)
        try:
            first = await gen.__anext__()
        except StopAsyncIteration:
            first = Delta(finish_reason="stop")
        except ProviderError as e:
            dur = time.perf_counter() - t0
            ctx.tr.add_upstream(f"upstream:{spec.provider}:{spec.name} FAILED {e.status}", t0, dur)
            S.breaker.failure(spec.provider)
            T.BREAKER.labels(spec.provider).set(1 if S.breaker.state(spec.provider) == "open" else 0)
            T.FALLBACKS.labels(spec.provider, str(e.status)).inc()
            ctx.fallbacks += 1
            last = e
            if not e.retryable:
                raise
            continue
        ctx.ttft_ms = (time.perf_counter() - t0) * 1000
        S.breaker.success(spec.provider, ctx.ttft_ms)
        T.BREAKER.labels(spec.provider).set(0)
        ctx.spec = spec
        return first, gen, t0
    raise last or ProviderError("gateway", 503, "no healthy provider available")


async def _drain(ctx: Ctx, first: Delta, gen, t_up: float):
    """Yield all deltas, tracking usage; time spent awaiting upstream is excluded from overhead."""
    d = first
    try:
        while True:
            p0 = time.perf_counter()
            if d.input_tokens is not None:
                ctx.in_tok = d.input_tokens
            if d.output_tokens is not None:
                ctx.out_tok = d.output_tokens
            if d.finish_reason:
                ctx.finish = d.finish_reason
            ctx.proc_s += time.perf_counter() - p0
            if d.text or d.tool_calls:
                yield d
            try:
                d = await gen.__anext__()
            except StopAsyncIteration:
                break
    finally:
        ctx.tr.add_upstream(f"upstream:{ctx.spec.provider}:{ctx.spec.name}", t_up, time.perf_counter() - t_up)


def _chunk(ctx: Ctx, model: str, delta: dict, finish=None) -> str:
    return "data: " + json.dumps({"id": f"chatcmpl-{ctx.id}", "object": "chat.completion.chunk",
                                  "created": ctx.created, "model": model,
                                  "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"


def _usage(ctx: Ctx) -> dict:
    return {"prompt_tokens": ctx.in_tok or 0, "completion_tokens": ctx.out_tok or 0,
            "total_tokens": (ctx.in_tok or 0) + (ctx.out_tok or 0)}


async def _stream_body(ctx: Ctx, first: Delta, gen, t_up: float, store_args):
    model = ctx.spec.name
    restorer = StreamRestorer(ctx.redactor)
    yield _chunk(ctx, model, {"role": "assistant", "content": ""})
    status, err = 200, ""
    try:
        async for d in _drain(ctx, first, gen, t_up):
            p0 = time.perf_counter()
            frames = []
            if d.text:
                out = restorer.feed(d.text)
                ctx.text_parts.append(out)
                if out:
                    frames.append(_chunk(ctx, model, {"content": out}))
            if d.tool_calls:
                frames.append(_chunk(ctx, model, {"tool_calls": _absorb_tools(ctx, d.tool_calls)}))
            ctx.proc_s += time.perf_counter() - p0
            for frame in frames:
                yield frame
        tail = restorer.flush()
        if tail:
            ctx.text_parts.append(tail)
            yield _chunk(ctx, model, {"content": tail})
        if tool_tail := _flush_tools(ctx):
            yield _chunk(ctx, model, {"tool_calls": tool_tail})
    except ProviderError as e:  # mid-stream failure: can't switch providers once bytes are sent
        status, err = 502, str(e)
        S.breaker.failure(ctx.spec.provider)
        yield "data: " + json.dumps({"error": {"message": str(e), "type": "upstream_error"}}) + "\n\n"
    except asyncio.CancelledError:  # client disconnected
        status, err = 499, "client disconnected"
        _finalize(ctx, status=status, error=err)
        raise
    _finalize(ctx, status=status, error=err, store_args=store_args if status == 200 else None)
    yield _chunk(ctx, model, {}, ctx.finish)
    if (ctx.req.stream_options or {}).get("include_usage"):
        yield "data: " + json.dumps({"id": f"chatcmpl-{ctx.id}", "object": "chat.completion.chunk",
                                     "created": ctx.created, "model": model, "choices": [],
                                     "usage": _usage(ctx)}) + "\n\n"
    await _settle()
    yield "data: [DONE]\n\n"


def _completion_body(ctx: Ctx, text: str, model: str | None = None) -> dict:
    message: dict = {"role": "assistant", "content": text}
    if ctx.tool_calls:
        message["content"] = text or None
        message["tool_calls"] = [{"id": e["id"], "type": "function",
                                  "function": {"name": e["name"], "arguments": "".join(e["args"])}}
                                 for _, e in sorted(ctx.tool_calls.items())]
    return {"id": f"chatcmpl-{ctx.id}", "object": "chat.completion", "created": ctx.created,
            "model": model or ctx.spec.name,
            "choices": [{"index": 0, "message": message, "finish_reason": ctx.finish}],
            "usage": _usage(ctx)}


def _absorb_tools(ctx: Ctx, tcs) -> list[dict]:
    """Accumulate tool-call fragments; return OpenAI-format delta fragments with PII placeholders
    restored in the arguments (the client's tool needs the real email/phone, the provider never saw it)."""
    out = []
    for tc in tcs:
        e = ctx.tool_calls.get(tc.index)
        first = e is None
        if first:
            e = ctx.tool_calls[tc.index] = {"id": tc.id or f"call_{new_id()}", "name": tc.name or "",
                                            "args": [], "r": StreamRestorer(ctx.redactor)}
        if tc.id:
            e["id"] = tc.id
        if tc.name:
            e["name"] = tc.name
        frag = e["r"].feed(tc.arguments) if tc.arguments else ""
        e["args"].append(frag)
        item: dict = {"index": tc.index, "function": {"arguments": frag}}
        if first:
            item.update(id=e["id"], type="function", function={"name": e["name"], "arguments": frag})
        out.append(item)
    return out


def _flush_tools(ctx: Ctx) -> list[dict]:
    out = []
    for i, e in sorted(ctx.tool_calls.items()):
        tail = e["r"].flush()
        if tail:
            e["args"].append(tail)
            out.append({"index": i, "function": {"arguments": tail}})
    return out


def _norm_message(m: dict) -> dict:
    out = {"role": m.get("role", "user"), "content": _text(m.get("content"))}
    for k in ("tool_calls", "tool_call_id", "name"):
        if m.get(k) is not None:
            out[k] = m[k]
    return out


def _serve_cache_hit(ctx: Ctx, hit):
    ctx.cache, ctx.cache_key, ctx.similarity = hit.kind, hit.key, hit.similarity
    ctx.spec = M.get(hit.model) or ctx.chain[0]
    text = ctx.redactor.restore(hit.response)
    ctx.text_parts = [text]
    ctx.in_tok, ctx.out_tok = count_messages(ctx.messages), count_text(text)
    ctx.pre_ms = ctx.tr.now_ms()
    _finalize(ctx, status=200, cached=True)
    if hit.kind == "semantic" and random.random() < settings.cache_verify_rate:
        # verify a sample of semantic hits against a fresh answer (never sees raw PII:
        # messages are redacted; the verifying model comes from the policy-allowed chain)
        _spawn(verify_cache_hit(providers=S.providers, judge=S.judge, safety=S.safety, qstore=S.quality,
                                cache=S.cache, messages=ctx.messages, spec=ctx.chain[0], cached_text=hit.response,
                                similarity=hit.similarity, route=ctx.cache_route, cache_key=hit.key))
    headers = {**_headers(ctx, provider="cache"), "x-gateway-similarity": f"{hit.similarity:.4f}",
               "x-gateway-region": "gateway"}
    if not ctx.req.stream:
        return JSONResponse(_completion_body(ctx, text), headers=headers)

    async def body():
        yield _chunk(ctx, ctx.spec.name, {"role": "assistant", "content": ""})
        for i in range(0, len(text), 64):
            yield _chunk(ctx, ctx.spec.name, {"content": text[i:i + 64]})
        yield _chunk(ctx, ctx.spec.name, {}, "stop")
        if (ctx.req.stream_options or {}).get("include_usage"):
            yield "data: " + json.dumps({"id": f"chatcmpl-{ctx.id}", "object": "chat.completion.chunk",
                                         "created": ctx.created, "model": ctx.spec.name, "choices": [],
                                         "usage": _usage(ctx)}) + "\n\n"
        await _settle()
        yield "data: [DONE]\n\n"
    return StreamingResponse(body(), media_type="text/event-stream", headers=headers)


def _finalize(ctx: Ctx, status: int, error: str = "", store_args=None, cached: bool = False) -> None:
    """Cost accounting + logging + cache fill + quality sampling. Slow parts run off the hot path."""
    text = "".join(ctx.text_parts)
    spec = ctx.spec or (ctx.chain[0] if ctx.chain else M.get(settings.baseline_model))
    in_tok = ctx.in_tok if ctx.in_tok is not None else count_messages(ctx.messages)
    out_tok = ctx.out_tok if ctx.out_tok is not None else (
        count_text(text) + sum(count_text("".join(e["args"])) for e in ctx.tool_calls.values()))
    ctx.in_tok, ctx.out_tok = in_tok, out_tok
    base = M.get(settings.baseline_model)
    cost = 0.0 if cached or status != 200 else spec.cost(in_tok, out_tok)
    baseline = base.cost(in_tok, out_tok) if status == 200 else 0.0
    total_ms = ctx.tr.now_ms()
    overhead_ms = ctx.pre_ms + ctx.proc_s * 1000 if not cached else total_ms

    # shadow-evaluate a sample of served answers against the policy-allowed reference model
    ref = M.reference_model(ctx.policy_pool) if ctx.policy_pool else None
    if (status == 200 and not cached and text and ref and ref.name != spec.name and not ctx.tool_calls
            and not ctx.has_tools and random.random() < ctx.tenant.shadow_rate):
        ctx.shadow = True
        # judge the redacted text the model actually produced
        served_text = ctx.redactor.redact(text)
        _spawn(shadow_evaluate(providers=S.providers, judge=S.judge, store=S.quality, messages=ctx.messages,
                               served=spec, served_text=served_text, task=ctx.task, ref_spec=ref))
        T.SHADOW_EVALS.inc()
    if status == 200 and ctx.skipped and ref and not ctx.has_tools and random.random() < settings.probe_rate:
        cand = M.get(random.choice(ctx.skipped))
        if cand and cand.name != ref.name:
            _spawn(probe_demoted(providers=S.providers, judge=S.judge, store=S.quality, messages=ctx.messages,
                                 candidate=cand, task=ctx.task, ref_spec=ref))
            T.QUALITY_PROBES.inc()

    rec = UsageRecord(
        id=ctx.id, ts=time.time(), tenant_id=ctx.tenant.id, requested_model=ctx.req.model, model=spec.name,
        provider="cache" if cached else spec.provider, task=ctx.task, status=status, cache=ctx.cache,
        input_tokens=in_tok, output_tokens=out_tok, cost_usd=round(cost, 8), baseline_cost_usd=round(baseline, 8),
        latency_ms=round(total_ms, 2), ttft_ms=round(ctx.ttft_ms if not cached else total_ms, 2),
        overhead_ms=round(overhead_ms, 3), fallbacks=ctx.fallbacks, pii_found=ctx.pii_found,
        stream=ctx.req.stream, error=error[:300], spans=ctx.tr.spans,
        workflow_id=ctx.wf_id, workflow_name=ctx.wf_name,
        region="gateway" if cached else (M.region_of(spec) if ctx.spec else ""),
        data_policy=ctx.tenant.pii_policy, allowed_regions="+".join(ctx.tenant.allowed_regions),
        data_route=ctx.data_route, cache_key=ctx.cache_key, cache_route=ctx.cache_route,
        similarity=round(ctx.similarity, 4), demoted_skipped=ctx.skipped, shadow=ctx.shadow)

    prov = rec.provider
    T.REQUESTS.labels(ctx.tenant.id, spec.name, prov, str(status), ctx.cache).inc()
    T.OVERHEAD.observe(overhead_ms / 1000)
    T.LATENCY.labels(prov).observe(total_ms / 1000)
    if status == 200:
        T.TTFT.labels(prov).observe(rec.ttft_ms / 1000)
        T.TOKENS.labels(ctx.tenant.id, spec.name, "input").inc(in_tok)
        T.TOKENS.labels(ctx.tenant.id, spec.name, "output").inc(out_tok)
        T.COST.labels(ctx.tenant.id, spec.name).inc(cost)
        if baseline > cost:
            T.SAVED.labels(ctx.tenant.id, "cache" if cached else "routing").inc(baseline - cost)
    ctx.tr.finish(model=spec.name, provider=prov, cache=ctx.cache, status=status, cost_usd=cost)

    async def persist():
        try:
            if cost:
                await S.limiter.add_spend(ctx.tenant.id, cost)
            if ctx.wf_id and status == 200:
                await S.workflows.add_cost(ctx.wf_id, cost, saved_by_cache=cached)
            await S.store.log(rec)
            if store_args and text and ctx.finish == "stop":
                scope, prompt, vec, tags = store_args
                # store the *redacted* text so raw PII never lands in the cache
                await S.cache.store_response(scope, prompt, vec, ctx.redactor.redact(text), spec.name,
                                             tenant=ctx.tenant.id, tags=tags)
        except Exception as e:  # never let accounting failures break requests
            print(f"[persist] {e!r}")
    _spawn(persist())


async def _sync_snapshots() -> None:
    """Pull quality + cache-safety stats written by other workers/pods."""
    while True:
        try:
            await S.quality.refresh()
            await S.safety.report()
        except Exception as e:
            print(f"[sync] {e!r}")
        await asyncio.sleep(3)


# ---------------------------------------------------------------- public endpoints
@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [{"id": "auto", "object": "model", "owned_by": "gateway"}] + [
        {"id": m.name, "object": "model", "owned_by": m.provider, "tier": m.tier,
         "pricing": {"input_per_mtok": m.input_price, "output_per_mtok": m.output_price},
         "mock": S.providers[m.provider].is_mock} for m in M.CATALOG.values()]}


@app.get("/healthz")
async def healthz():
    return {"ok": True, "backends": {k: v for k, v in S.backends.items() if k != "pools"}}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------- admin API
class TenantIn(BaseModel):
    id: str
    name: str
    rpm: int = 600
    tpm: int = 200_000
    monthly_budget_usd: float = 100.0
    routing_policy: str = "balanced"
    pii_redaction: bool = True
    cache_enabled: bool = True
    allowed_models: list[str] = []
    shadow_rate: float = 0.05
    quality_floor: float = 0.80
    pii_policy: str = "redact"
    allowed_regions: list[str] = []


async def _overview(window: int) -> dict:
    if isinstance(S.store, PostgresStore):
        await S.store.flush()
        return await pg_overview(S.store.pool, window)
    return overview(await S.store.recent(time.time() - window), window)


@app.get("/admin/overview")
async def admin_overview(window: int = 3600, x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    data = await _overview(window)
    data["providers"] = {p: {**S.breaker.snapshot().get(p, {"state": "closed", "requests": 0}),
                             "mock": prov.is_mock, "forced_down": getattr(prov, "forced_down", False)}
                         for p, prov in S.providers.items()}
    data["cache"] = {"entries": await S.cache.store.size(), "threshold": S.cache.threshold,
                     "embedder": type(S.cache.embedder).__name__}
    data["backends"] = {k: v for k, v in S.backends.items() if k != "pools"}
    return data


@app.get("/admin/requests")
async def admin_requests(limit: int = 100, x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    recs = await S.store.recent(time.time() - 86400, limit)
    return [{k: v for k, v in asdict(r).items() if k != "spans"} for r in reversed(recs)]


@app.get("/admin/requests/{rid}")
async def admin_request(rid: str, x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    r = await S.store.get(rid)
    if not r:
        raise HTTPException(404, "request not found")
    return asdict(r)


@app.get("/admin/tenants")
async def admin_tenants(x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    out = []
    for t in await S.store.list_tenants():
        out.append({**asdict(t), "spent_usd": round(await S.limiter.get_spend(t.id), 6)})
    return out


@app.post("/admin/tenants")
async def admin_create_tenant(body: TenantIn, x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    t = Tenant(**body.model_dump())
    await S.store.create_tenant(t)
    key = await S.store.create_key(t.id)
    return {"tenant": asdict(t), "api_key": key}


@app.put("/admin/tenants/{tid}")
async def admin_update_tenant(tid: str, body: TenantIn, x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    if not await S.store.get_tenant(tid):
        raise HTTPException(404, "tenant not found")
    t = Tenant(**{**body.model_dump(), "id": tid})
    await S.store.update_tenant(t)
    return asdict(t)


@app.post("/admin/tenants/{tid}/keys")
async def admin_new_key(tid: str, x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    if not await S.store.get_tenant(tid):
        raise HTTPException(404, "tenant not found")
    return {"api_key": await S.store.create_key(tid)}


@app.post("/admin/providers/{name}/toggle")
async def admin_toggle_provider(name: str, x_admin_token: str | None = Header(None)):
    """Chaos switch: force a (mock) provider down to demo automatic failover."""
    require_admin(x_admin_token)
    prov = S.providers.get(name)
    if not prov or not hasattr(prov, "forced_down"):
        raise HTTPException(400, "only mock providers can be toggled")
    prov.forced_down = not prov.forced_down
    return {"provider": name, "forced_down": prov.forced_down}


@app.post("/admin/cache/threshold")
async def admin_threshold(value: float, x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    if not 0.5 <= value <= 1.0:
        raise HTTPException(400, "threshold must be in [0.5, 1.0]")
    S.cache.threshold = value
    return {"threshold": value}


@app.post("/admin/simulate")
async def admin_simulate(request: Request, n: int = 60, x_admin_token: str | None = Header(None)):
    """Fire realistic synthetic traffic through the real pipeline (fills the dashboard)."""
    require_admin(x_admin_token)
    from .traffic import run_traffic
    if settings.serverless:
        # one invocation, in-process via ASGI: state lands in this instance's memory and the
        # function isn't frozen mid-simulation
        import httpx
        n = min(n, 250)
        await run_traffic("http://gateway.internal", n, concurrency=16, transport=httpx.ASGITransport(app=app))
        await _settle()
        return {"started": True, "completed": True, "requests": n}
    _spawn(run_traffic(str(request.base_url).rstrip("/"), min(n, 2000)))
    return {"started": True, "requests": n}


# ---------------------------------------------------------------- client-facing feature APIs
class FeedbackIn(BaseModel):
    request_id: str
    rating: str            # "good" | "bad"
    comment: str = ""


@app.post("/v1/feedback")
async def feedback(body: FeedbackIn, authorization: str | None = Header(None)):
    """End-user thumbs up/down. A 'bad' rating on a cached answer deletes that cache entry
    and counts as a false hit for the route (which tightens its similarity threshold)."""
    tenant = await authenticate(authorization)
    if body.rating not in ("good", "bad"):
        raise HTTPException(400, "rating must be 'good' or 'bad'")
    rec = await S.store.get(body.request_id)
    if not rec or rec.tenant_id != tenant.id:
        raise HTTPException(404, "request not found")
    good = body.rating == "good"
    action = "recorded"
    if rec.cache in ("exact", "semantic"):
        await S.safety.record(rec.cache_route or f"{tenant.id}:{rec.task}", false_hit=not good, source="feedback")
        if not good and rec.cache_key:
            await S.cache.delete(rec.cache_key)
            action = "cache entry removed; route threshold re-evaluated"
    else:
        await S.quality.record_feedback(rec.task, rec.model, good)
    return {"ok": True, "action": action}


class InvalidateIn(BaseModel):
    tags: list[str]


@app.post("/v1/cache/invalidate")
async def cache_invalidate(body: InvalidateIn, authorization: str | None = Header(None)):
    """Call when a source document changes, e.g. tags=["doc:refund-policy"]. Removes every cached
    answer that was produced with that tag (requests send it via the x-cache-tags header)."""
    tenant = await authenticate(authorization)
    n = await S.cache.invalidate(tenant.id, [t for t in body.tags if t])
    return {"ok": True, "invalidated": n}


class OutcomeIn(BaseModel):
    outcome: str                 # e.g. "resolved", "escalated", "converted"
    success: bool = True
    value_usd: float = 0.0       # optional business value, enables ROI


@app.post("/v1/workflows/{wf_id}/outcome")
async def workflow_outcome(wf_id: str, body: OutcomeIn, authorization: str | None = Header(None)):
    tenant = await authenticate(authorization)
    st = await S.workflows.outcome(wf_id, tenant.id, body.outcome, body.success, body.value_usd)
    if st is None:
        raise HTTPException(404, "workflow not found")
    return {"ok": True, "workflow": wf_id, "cost_usd": round(float(st.get("cost", 0)), 6),
            "calls": int(float(st.get("calls", 0)))}


@app.get("/v1/workflows/{wf_id}")
async def workflow_get(wf_id: str, authorization: str | None = Header(None)):
    tenant = await authenticate(authorization)
    st = await S.kv.hgetall(f"wf:{wf_id}")
    if not st or st.get("tenant") != tenant.id:
        raise HTTPException(404, "workflow not found")
    from .workflows import _typed
    return _typed(st)


# ---------------------------------------------------------------- admin: quality / workflows / compliance
@app.get("/admin/quality")
async def admin_quality(window: int = 86400, x_admin_token: str | None = Header(None)):
    """Quality-verified savings: judged quality per (task, model), demotions, and the
    traffic-weighted 'quality retained' next to the money saved."""
    require_admin(x_admin_token)
    stats = await S.quality.refresh()
    floors = {t.id: t.quality_floor for t in await S.store.list_tenants()}
    default_floor = min(floors.values()) if floors else 0.8
    matrix = []
    for (task, model), v in sorted(stats.items()):
        enough = v["n"] >= settings.quality_min_samples
        demoted_for = sorted(t for t, f in floors.items() if S.quality.demoted(task, model, f))
        ci = S.quality.interval(task, model)
        status = ("insufficient data" if not enough else "ok" if not demoted_for
                  else "demoted" if len(demoted_for) == len(floors) else "demoted for " + ", ".join(demoted_for))
        matrix.append({"task": task, "model": model, "samples": round(v["n"], 1), "total_samples": v["total"],
                       "ci95": [round(ci[0], 3), round(ci[1], 3)] if ci else None,
                       "quality": round(v["mean"], 3) if v["mean"] is not None else None,
                       "status": status, "demoted_for": demoted_for,
                       "feedback_good": v["fb_good"], "feedback_bad": v["fb_bad"]})
    ov = await _overview(window)
    safety = await S.safety.report()
    # traffic-weighted quality: judged score for routed traffic, reference model = 1.0,
    # cache hits = measured cache precision for that route
    weighted = total = 0.0
    ref = M.reference_model(list(M.CATALOG.values())).name
    cache_prec = {r.split(":", 1)[1]: 1 - (v["false_hit_rate"] or 0) for r, v in safety.items() if v["verified"] >= 10}
    unmeasured = 0
    for key, g in ov.get("by_task_model", {}).items():
        task, model = key.split("|", 1)
        if model == ref:
            q = 1.0
        elif model == "cache":
            q = cache_prec.get(task)
        else:
            q = S.quality.estimate(task, model)
        if q is None:
            unmeasured += g["requests"]
            continue
        weighted += q * g["requests"]
        total += g["requests"]
    meta = await S.kv.hgetall("q:meta")
    eval_usd = float(meta.get("eval_usd", 0))
    t = ov["totals"]
    return {
        "judge": S.backends.get("judge"),
        "min_samples": settings.quality_min_samples,
        "quality_floor": default_floor,
        "floors": floors,
        "headline": {
            "saved_usd": t["saved_usd"], "savings_pct": t["savings_pct"],
            "quality_retained": round(weighted / total, 4) if total else None,
            "measured_share": round(total / (total + unmeasured), 3) if total + unmeasured else 0,
            "eval_spend_usd": round(eval_usd, 6),
            "net_saved_usd": round(t["saved_usd"] - eval_usd, 6),
        },
        "matrix": matrix,
        "cache_safety": safety,
    }


@app.post("/admin/quality/reset")
async def admin_quality_reset(x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    await S.quality.reset()
    return {"ok": True}


@app.get("/admin/workflows")
async def admin_workflows(x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    return await S.workflows.report()


@app.post("/admin/workflows/{wf_id}/kill")
async def admin_kill_workflow(wf_id: str, x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    if not await S.workflows.kill(wf_id):
        raise HTTPException(404, "workflow not found")
    return {"ok": True, "killed": wf_id}


async def _audit_rows(window: int) -> list:
    """Lightweight per-request residency facts (no full JSON parse in Postgres mode)."""
    since = time.time() - window
    if isinstance(S.store, PostgresStore):
        await S.store.flush()
        rows = await S.store.pool.fetch(
            "SELECT id, ts, tenant_id, model, provider, status, data->>'region' AS region, "
            "data->>'data_policy' AS data_policy, data->>'allowed_regions' AS allowed_regions, "
            "coalesce((data->>'pii_found')::int,0) AS pii_found, data->>'data_route' AS data_route "
            "FROM usage_logs WHERE ts >= $1 ORDER BY ts DESC LIMIT 100000", since)
        return [SimpleNamespace(**dict(r)) for r in rows]
    return [SimpleNamespace(id=r.id, ts=r.ts, tenant_id=r.tenant_id, model=r.model, provider=r.provider,
                            status=r.status, region=r.region, data_policy=r.data_policy,
                            allowed_regions=r.allowed_regions, pii_found=r.pii_found, data_route=r.data_route)
            for r in await S.store.recent(since)]


@app.get("/admin/compliance")
async def admin_compliance(window: int = 86400, x_admin_token: str | None = Header(None)):
    """Where did data actually go? Per tenant: requests (and PII requests) by processing region,
    plus an independent policy audit of every logged request."""
    require_admin(x_admin_token)
    rows = await _audit_rows(window)
    cfg = {t.id: t for t in await S.store.list_tenants()}
    tenants: dict[str, dict] = {}
    violations = []
    for r in rows:
        c = cfg.get(r.tenant_id)
        t = tenants.setdefault(r.tenant_id, {"requests": 0, "pii_requests": 0, "by_region": {},
                                             "pii_by_region": {}, "blocked_pii": 0,
                                             "policy": c.pii_policy if c else r.data_policy,
                                             "allowed_regions": "+".join(c.allowed_regions) if c and c.allowed_regions
                                             else "any"})
        t["requests"] += 1
        region = r.region or ("blocked" if r.status == 422 else "none")
        t["by_region"][region] = t["by_region"].get(region, 0) + 1
        if r.pii_found:
            t["pii_requests"] += 1
            t["pii_by_region"][region] = t["pii_by_region"].get(region, 0) + 1
            if r.status == 422:
                t["blocked_pii"] += 1
        v = P.violation(r)
        if v:
            violations.append({"id": r.id, "tenant": r.tenant_id, "detail": v})
    return {"window_s": window, "audited_requests": len(rows), "violations": len(violations),
            "violation_samples": violations[:20], "tenants": tenants,
            "regions": {p: r for p, r in (kv.split("=", 1) for kv in settings.provider_regions.split(","))}}


@app.get("/admin/compliance.csv")
async def admin_compliance_csv(window: int = 86400, token: str | None = None,
                               x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token or token)
    rows = await _audit_rows(window)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["request_id", "timestamp_utc", "tenant", "status", "pii_values", "policy", "allowed_regions",
                "processed_region", "provider", "model", "route_decision", "violation"])
    for r in rows:
        w.writerow([r.id, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r.ts)), r.tenant_id, r.status,
                    r.pii_found, r.data_policy, r.allowed_regions or "any", r.region, r.provider, r.model,
                    r.data_route, P.violation(r) or ""])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"content-disposition": "attachment; filename=compliance-report.csv"})


# ---------------------------------------------------------------- dashboard
DASHBOARD = Path(os.getenv("DASHBOARD_DIR", Path(__file__).resolve().parents[2] / "dashboard"))


@app.get("/", include_in_schema=False)
async def dashboard():
    return FileResponse(DASHBOARD / "index.html")
