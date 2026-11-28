"""Provider adapter interface.

Every provider is normalised to one primitive: an async stream of `Delta`s.
Non-streaming responses aggregate that stream, so both modes share one code path.

Messages and tools use the OpenAI chat format everywhere inside the gateway;
each adapter translates to and from its provider's native format.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from collections.abc import AsyncIterator

from ..models import ModelSpec


@dataclass
class ToolCallDelta:
    """A fragment of a tool call, in OpenAI streaming semantics: the first fragment for an
    `index` carries id + name, later fragments append to `arguments` (a JSON string)."""
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""


@dataclass
class Delta:
    text: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None   # stop | length | tool_calls
    tool_calls: list[ToolCallDelta] | None = None


class ProviderError(Exception):
    """A failure that may trigger fallback to another model."""

    def __init__(self, provider: str, status: int | None, message: str):
        super().__init__(f"{provider}: {status} {message}")
        self.provider, self.status, self.message = provider, status, message

    @property
    def retryable(self) -> bool:
        return self.status is None or self.status in (408, 409, 429) or self.status >= 500


class Provider(Protocol):
    name: str
    is_mock: bool

    def stream(self, spec: ModelSpec, messages: list[dict], params: dict) -> AsyncIterator[Delta]: ...
