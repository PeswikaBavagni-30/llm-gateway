"""Runtime settings from environment variables (12-factor)."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Infra. Empty => in-memory fallback (local dev / tests).
    redis_url: str = os.getenv("REDIS_URL", "")
    database_url: str = os.getenv("DATABASE_URL", "")

    # Provider credentials. Missing key => that provider is served by the mock adapter.
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    ollama_url: str = os.getenv("OLLAMA_URL", "")  # e.g. http://localhost:11434/v1
    # Out-of-process OpenAI-compatible mock (loadtest/mock_upstream.py) for keyless providers.
    mock_upstream_url: str = os.getenv("MOCK_UPSTREAM_URL", "")

    # Gateway behaviour
    admin_token: str = os.getenv("ADMIN_TOKEN", "admin-dev")
    cache_enabled: bool = _bool("CACHE_ENABLED", True)
    cache_threshold: float = float(os.getenv("CACHE_THRESHOLD", "0.85"))
    cache_ttl_s: int = int(os.getenv("CACHE_TTL_S", "86400"))
    embedder: str = os.getenv("EMBEDDER", "hash")  # hash | minilm
    # Latency budgets: the cache/limiter must never make a request slower than going upstream.
    cache_budget_ms: float = float(os.getenv("CACHE_LOOKUP_BUDGET_MS", "8"))
    limiter_budget_ms: float = float(os.getenv("LIMITER_BUDGET_MS", "5"))
    baseline_model: str = os.getenv("BASELINE_MODEL", "claude-sonnet-5-5")
    mock_failure_rate: float = float(os.getenv("MOCK_FAILURE_RATE", "0.0"))
    mock_latency_scale: float = float(os.getenv("MOCK_LATENCY_SCALE", "1.0"))
    # Quality-verified routing
    judge_model: str = os.getenv("JUDGE_MODEL", "claude-sonnet-5-5")
    quality_min_samples: int = int(os.getenv("QUALITY_MIN_SAMPLES", "12"))
    quality_window: int = int(os.getenv("QUALITY_WINDOW", "200"))        # decay horizon (samples)
    probe_rate: float = float(os.getenv("QUALITY_PROBE_RATE", "0.05"))   # re-test demoted routes
    cache_verify_rate: float = float(os.getenv("CACHE_VERIFY_RATE", "0.05"))
    # Agent / workflow guards
    workflow_loop_threshold: int = int(os.getenv("WORKFLOW_LOOP_THRESHOLD", "4"))
    workflow_degrade_at: float = float(os.getenv("WORKFLOW_DEGRADE_AT", "0.8"))
    # Data residency: where each provider processes data. Demo assumption: Gemini via an EU
    # endpoint. Set this to match YOUR provider contracts.
    provider_regions: str = os.getenv("PROVIDER_REGIONS", "anthropic=us,openai=us,gemini=eu,ollama=local")
    # Serverless (Vercel/Lambda): no lifespan guarantee, no work after the response is sent.
    serverless: bool = _bool("SERVERLESS", bool(os.getenv("VERCEL")))
    seed_demo_tenants: bool = _bool("SEED_DEMO_TENANTS", True)
    otel_endpoint: str = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    request_timeout_s: float = float(os.getenv("UPSTREAM_TIMEOUT_S", "60"))


settings = Settings()
