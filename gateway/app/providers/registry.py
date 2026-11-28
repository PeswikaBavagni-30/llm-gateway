"""Builds one adapter per provider; providers without credentials get a mock."""
from __future__ import annotations

from ..config import settings
from .base import Provider
from .http_providers import Anthropic, Gemini, OpenAICompatible
from .mock import MockProvider


def _mock(name: str) -> Provider:
    if settings.mock_upstream_url:
        p = OpenAICompatible(name, settings.mock_upstream_url, "")
        p.is_mock = True
        return p
    return MockProvider(name)


def build() -> dict[str, Provider]:
    s = settings
    return {
        "openai": OpenAICompatible("openai", s.openai_base_url, s.openai_api_key) if s.openai_api_key else _mock("openai"),
        "anthropic": Anthropic(s.anthropic_api_key) if s.anthropic_api_key else _mock("anthropic"),
        "gemini": Gemini(s.gemini_api_key) if s.gemini_api_key else _mock("gemini"),
        "ollama": OpenAICompatible("ollama", s.ollama_url, "") if s.ollama_url else _mock("ollama"),
    }
