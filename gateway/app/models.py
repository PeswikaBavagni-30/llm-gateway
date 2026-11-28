"""Model catalog: providers, tiers, prices (USD per 1M tokens) and latency priors.

Anthropic prices are first-party list prices (Nov 2026). Other providers change
prices often -- verify and edit here.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str            # public name clients use
    provider: str        # openai | anthropic | gemini | ollama
    upstream: str        # id sent to the provider
    tier: str            # small | mid | large
    input_price: float
    output_price: float
    ttft_ms: int         # prior for time-to-first-token (mock + router cold start)
    tok_per_s: int       # prior for generation speed
    quality: float       # 0..1 rough capability score used by the router

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000


CATALOG: dict[str, ModelSpec] = {m.name: m for m in [
    ModelSpec("claude-opus-5-5", "anthropic", "claude-opus-5-5", "large", 4.00, 20.00, 900, 60, 0.97),
    ModelSpec("claude-sonnet-5-5", "anthropic", "claude-sonnet-5-5", "mid", 2.00, 10.00, 600, 90, 0.92),
    ModelSpec("claude-haiku-5-5", "anthropic", "claude-haiku-5-5", "small", 0.10, 0.50, 300, 180, 0.80),
    ModelSpec("gpt-5", "openai", "gpt-5", "large", 1.25, 10.00, 1100, 55, 0.95),
    ModelSpec("gpt-5-mini", "openai", "gpt-5-mini", "small", 0.25, 2.00, 450, 140, 0.82),
    ModelSpec("gemini-2.5-pro", "gemini", "gemini-2.5-pro", "large", 1.25, 10.00, 1000, 70, 0.93),
    ModelSpec("gemini-2.5-flash", "gemini", "gemini-2.5-flash", "mid", 0.30, 2.50, 400, 200, 0.85),
    ModelSpec("llama-3.1-8b", "ollama", "llama3.1:8b", "small", 0.0, 0.0, 250, 60, 0.65),
]}

TIER_ORDER = ["small", "mid", "large"]


def get(name: str) -> ModelSpec | None:
    return CATALOG.get(name)


def region_of(spec: ModelSpec) -> str:
    from .config import settings
    regions = dict(kv.split("=", 1) for kv in settings.provider_regions.split(",") if "=" in kv)
    return regions.get(spec.provider, "unknown")


def reference_model(pool: list[ModelSpec]) -> ModelSpec:
    """The quality yardstick: the most capable model the policy allows."""
    return max(pool, key=lambda m: m.quality)
