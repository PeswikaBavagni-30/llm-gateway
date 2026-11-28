"""Vercel entrypoint: serves the whole gateway (API + dashboard) as one Python function.

On Vercel the gateway runs in serverless demo mode: in-memory state, mock providers
(unless you add provider keys as Vercel env vars), work finished before each response.
For the full stack (Redis, Postgres/pgvector, Grafana, Jaeger) use docker compose.
"""
import os
import sys
from urllib.parse import parse_qsl, urlencode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gateway"))
os.environ.setdefault("DASHBOARD_DIR", os.path.join(ROOT, "dashboard"))
os.environ.setdefault("SERVERLESS", "1")
os.environ.setdefault("MOCK_LATENCY_SCALE", "0.15")

from app.main import app as gateway  # noqa: E402


async def app(scope, receive, send):
    """vercel.json rewrites every URL to /api/index?__path=/<original path>; restore the
    original path (and the caller's own query string) before handing over to FastAPI."""
    if scope["type"] == "http":
        params = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
        orig = next((v for k, v in params if k == "__path"), None)
        if orig is not None:
            path = "/" + orig.lstrip("/")
            qs = urlencode([(k, v) for k, v in params if k != "__path"]).encode()
            scope = {**scope, "path": path, "raw_path": path.encode(), "query_string": qs}
    await gateway(scope, receive, send)
