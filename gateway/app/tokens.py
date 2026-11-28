"""Token counting: tiktoken when installed, else a ~4 chars/token estimate.

Billing uses the provider's reported usage. These estimates are only for
pre-flight rate-limit/budget checks and for upstreams that don't report usage.
"""
from __future__ import annotations

try:
    import tiktoken
    _enc = tiktoken.get_encoding("o200k_base")
except Exception:  # pragma: no cover
    _enc = None


def count_text(text: str) -> int:
    if not text:
        return 0
    if _enc is not None:
        return len(_enc.encode(text, disallowed_special=()))
    return max(1, len(text) // 4)


def count_messages(messages: list[dict]) -> int:
    return sum(count_text(m.get("content") or "") + 4 for m in messages) + 2
