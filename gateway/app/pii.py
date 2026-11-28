"""PII redaction before requests leave the network, and restoration in responses.

Detected values are swapped for stable placeholders (<EMAIL_1>, <PHONE_1>, ...).
The model reasons over placeholders; the gateway maps them back in the
response, including across streaming chunk boundaries.
"""
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{3}\)?[ .-]?)\d{3}[ .-]?\d{4}(?!\w)")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    # Names: "my name is X", "I am X", "Mr./Ms./Dr. X". Optional NER via Presidio is a drop-in upgrade.
    ("PERSON", re.compile(r"(?:(?<=my name is )|(?<=I am )|(?<=I'm )|(?<=Mr\. )|(?<=Ms\. )|(?<=Mrs\. )|(?<=Dr\. ))"
                          r"[A-Z][a-z]+(?: [A-Z][a-z]+)?")),
]

_PLACEHOLDER = re.compile(r"<(?:EMAIL|CARD|SSN|PHONE|IP|PERSON)_\d+>")


class Redactor:
    def __init__(self) -> None:
        self.forward: dict[str, str] = {}   # value -> placeholder
        self.reverse: dict[str, str] = {}   # placeholder -> value
        self.counts: dict[str, int] = {}

    def _sub(self, kind: str, value: str) -> str:
        if value not in self.forward:
            self.counts[kind] = self.counts.get(kind, 0) + 1
            ph = f"<{kind}_{self.counts[kind]}>"
            self.forward[value], self.reverse[ph] = ph, value
        return self.forward[value]

    def redact(self, text: str) -> str:
        for kind, pat in _PATTERNS:
            text = pat.sub(lambda m, k=kind: self._sub(k, m.group(0)), text)
        return text

    def redact_messages(self, messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            m = {**m, "content": self.redact(m.get("content") or "")}
            if m.get("tool_calls"):  # arguments echoed back from earlier turns hold restored real values
                calls = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    calls.append({**tc, "function": {**fn, "arguments": self.redact(fn.get("arguments") or "")}})
                m["tool_calls"] = calls
            out.append(m)
        return out

    def restore(self, text: str) -> str:
        if not self.reverse:
            return text
        return _PLACEHOLDER.sub(lambda m: self.reverse.get(m.group(0), m.group(0)), text)

    @property
    def found(self) -> int:
        return len(self.reverse)


class StreamRestorer:
    """Restores placeholders in a token stream where '<EMAIL_1>' may be split across chunks."""

    def __init__(self, redactor: Redactor):
        self.r, self.buf = redactor, ""

    def feed(self, chunk: str) -> str:
        if not self.r.reverse:
            return chunk
        self.buf += chunk
        cut = self.buf.rfind("<")
        if cut != -1 and ">" not in self.buf[cut:] and len(self.buf) - cut <= 12:
            ready, self.buf = self.buf[:cut], self.buf[cut:]   # hold back a possible partial placeholder
        else:
            ready, self.buf = self.buf, ""
        return self.r.restore(ready)

    def flush(self) -> str:
        out, self.buf = self.r.restore(self.buf), ""
        return out
