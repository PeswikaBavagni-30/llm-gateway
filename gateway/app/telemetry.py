"""Prometheus metrics, per-request span timeline and optional OpenTelemetry export."""
from __future__ import annotations

import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

from .config import settings

REQUESTS = Counter("gateway_requests_total", "Requests", ["tenant", "model", "provider", "status", "cache"])
TOKENS = Counter("gateway_tokens_total", "Tokens", ["tenant", "model", "direction"])
COST = Counter("gateway_cost_usd_total", "Spend in USD", ["tenant", "model"])
SAVED = Counter("gateway_saved_usd_total", "Savings vs baseline model, USD", ["tenant", "reason"])
OVERHEAD = Histogram("gateway_overhead_seconds", "Time spent inside the gateway (excludes upstream)",
                     buckets=(.0005, .001, .002, .003, .005, .008, .01, .015, .025, .05, .1))
LATENCY = Histogram("gateway_request_seconds", "End-to-end latency", ["provider"],
                    buckets=(.05, .1, .25, .5, 1, 2, 4, 8, 16, 32))
TTFT = Histogram("gateway_ttft_seconds", "Time to first token", ["provider"],
                 buckets=(.01, .05, .1, .25, .5, 1, 2, 4))
FALLBACKS = Counter("gateway_fallbacks_total", "Provider fallbacks", ["from_provider", "reason"])
BREAKER = Gauge("gateway_breaker_open", "1 when circuit is open", ["provider"])
CACHE_TIMEOUTS = Counter("gateway_cache_lookup_timeouts_total", "Cache lookups that exceeded the latency budget")
LIMITER_DEGRADED = Counter("gateway_limiter_degraded_total", "Rate-limit checks served by the local fallback limiter")
LOOP_LAG = Histogram("gateway_event_loop_lag_seconds", "Event-loop scheduling lag (blocking/CPU starvation)",
                     buckets=(.001, .002, .005, .01, .025, .05, .1, .25, .5))
QUALITY_PROBES = Counter("gateway_quality_probes_total", "Background re-tests of demoted routes")
SHADOW_EVALS = Counter("gateway_shadow_evals_total", "Served answers sampled for quality evaluation")
WORKFLOW_BLOCKED = Counter("gateway_workflow_blocked_total", "Agent/workflow calls blocked", ["reason"])
PII = Counter("gateway_pii_redactions_total", "PII values redacted", ["tenant"])

_tracer = None
if settings.otel_endpoint:
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        tp = TracerProvider(resource=Resource.create({"service.name": "llm-gateway"}))
        tp.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_endpoint + "/v1/traces")))
        trace.set_tracer_provider(tp)
        _tracer = trace.get_tracer("llm-gateway")
    except Exception as e:  # pragma: no cover
        print(f"[telemetry] OpenTelemetry disabled: {e}")


class Trace:
    """Lightweight span recorder. Always records locally (shown in the dashboard
    waterfall); mirrors spans to OpenTelemetry when it is configured."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.spans: list[tuple[str, float, float]] = []
        self.upstream_s = 0.0  # time spent waiting on providers
        self._root = _tracer.start_span("chat.completions") if _tracer else None

    def now_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    @contextmanager
    def span(self, name: str, upstream: bool = False):
        s = time.perf_counter()
        otel = None
        if _tracer:
            from opentelemetry import trace
            otel = _tracer.start_span(name, context=trace.set_span_in_context(self._root))
        try:
            yield
        finally:
            d = time.perf_counter() - s
            self.spans.append((name, round((s - self.t0) * 1000, 3), round(d * 1000, 3)))
            if upstream:
                self.upstream_s += d
            if otel:
                otel.end()

    def add_upstream(self, name: str, start_s: float, dur_s: float) -> None:
        self.spans.append((name, round((start_s - self.t0) * 1000, 3), round(dur_s * 1000, 3)))
        self.upstream_s += dur_s

    def finish(self, **attrs) -> None:
        if self._root:
            for k, v in attrs.items():
                self._root.set_attribute(f"gateway.{k}", v)
            self._root.end()


async def loop_lag_monitor(interval: float = 0.05) -> None:
    """Sleeps `interval` and measures how late it wakes up: >0 means the loop was blocked."""
    import asyncio
    while True:
        t = time.perf_counter()
        await asyncio.sleep(interval)
        LOOP_LAG.observe(max(0.0, time.perf_counter() - t - interval))
