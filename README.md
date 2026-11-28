# LLM Gateway: proves its savings

[![CI](https://github.com/PeswikaBavagni-30/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/PeswikaBavagni-30/llm-gateway/actions/workflows/ci.yml)

**Live demo:** https://llm-gateway-snowy.vercel.app (serverless demo mode: mock providers, in-memory state; admin token `admin-dev`; click **Simulate traffic**)

An OpenAI-compatible LLM gateway built around the questions existing gateways leave open:

| Question a CTO / CFO / compliance officer asks | What most gateways give you | What this gateway does |
|---|---|---|
| *"We routed to cheaper models. Did answers get worse?"* | Cost dashboards; quality is a separate eval project | **Quality-verified routing**: continuously judges a sample of live traffic against the best allowed model, reports *"saved $X at Y% quality retained"*, and auto-demotes models that fall below each team's quality floor |
| *"What does one resolved ticket cost us?"* | Cost per request / per key | **Cost per business outcome**: groups calls into workflows (agent runs), takes the outcome from the app, reports cost per *successful* outcome including failed runs, and ROI |
| *"Can a buggy agent burn our budget overnight?"* | Rate limits per key | **Agent guards**: per-run $ and call budgets, loop detection, a kill switch, and automatic downgrade to cheaper models when a run nears its budget |
| *"Can we trust semantic caching?"* | A similarity threshold you guess | **Verified cache**: entity guard, freshness classes, invalidation by source-document tag, user feedback, judge-verified hits, and **per-route thresholds that tighten automatically** when false hits are measured |
| *"Prove PII never left our infrastructure / the EU."* | PII masking | **Data-residency routing**: per-tenant region and PII policies enforced *before* routing, plus an **independent per-request audit** and a CSV compliance report |

Underneath it's a complete gateway: drop-in OpenAI API with streaming and **tool/function calling**, routing across Anthropic / OpenAI / Gemini / local Llama, failover with circuit breakers, per-team budgets and rate limits, PII redaction, OpenTelemetry / Prometheus / Grafana. Gateway overhead is **~1 ms p50**.

---

## 1. Quality-verified routing

```
served request ──(sampled, e.g. 5%)──► re-run on REFERENCE model (best model the tenant's data policy allows)
                                     └► LLM judge: "how good is the served answer vs the reference?" → 0..1
                                                    ▼
                         quality[task, model]  ──►  router skips (task, model) routes below the tenant's floor
```
* Scores are kept per **task class × model**. A small model can be great for FAQs and poor at reasoning, and both facts get used.
* **Per-tenant quality floors.** In the demo, `team-search` requires 0.95. Claude Haiku was measured at 0.925 on simple tasks, so the gateway moved that team's simple traffic to a model that scored 0.97. Other teams (floor 0.80) keep the cheaper model.
* **Demotion needs statistical confidence, not a raw average.** A route is demoted only when the one-sided 95% *upper* bound of its mean score is below the floor (and after `QUALITY_MIN_SAMPLES`). Borderline noise doesn't flap routes, and the dashboard shows each route's confidence interval.
* **Scores decay and demoted models are re-probed.** Statistics are exponentially decayed (`QUALITY_WINDOW`), and a sample of requests (`QUALITY_PROBE_RATE`) re-tests demoted models *in the background*. Users never see the probe's answer, but an improved model earns its way back.
* **The judge itself is measured.** `eval/judge_agreement.py` runs the judge over a hand-labelled set (correct paraphrases, verbose-but-correct, subtly wrong, incomplete, unsafe) and reports Cohen's kappa, Spearman correlation and every disagreement. `--swap` checks position bias. Tool-calling turns are not shadow-judged (actions, not answers).
* **Hard policy beats soft quality.** If data policy says PII may only go to the self-hosted model, a low quality score never routes it to the cloud. The reference model is also chosen from the policy-allowed pool, so evaluation never sends data where the request couldn't go.
* Honest accounting: the dashboard shows **evaluation spend** and **net savings** after paying for the measurement.
* Judge: `JUDGE_MODEL` (default `claude-sonnet-5-5`). Without an API key for the judge, a **simulated judge** derived from model priors keeps the loop demoable for free. The dashboard labels it `(simulated)`.

## Tool / function calling
OpenAI-format `tools`, `tool_choice`, `parallel_tool_calls`, assistant `tool_calls` and `tool` messages work across every provider. The gateway translates them to Anthropic `tool_use`/`tool_result` blocks (parallel results merged into one user turn) and Gemini `functionCall`/`functionResponse`, and streams tool calls back as standard OpenAI deltas.
* **PII inside tool arguments is restored** for the client. If a user says "email anna@x.com", the model only ever sees `<EMAIL_1>`, while your `send_email` tool receives the real address, even when the placeholder is split across streamed argument fragments. Arguments echoed back in later turns are re-redacted.
* Forced `tool_choice` is downgraded to `auto` for Claude models that reject it (Opus 5.5, Sonnet 5.5).
* Tool-using requests get their own task class (`tool_use`, at least mid tier), are never cached (a tool call is an action, not an answer), and still get workflow budgets and loop detection, which is where agent guards matter most.

## 2. Cost per business outcome

```http
POST /v1/chat/completions
x-workflow-id: tkt-8812          # one agent run / feature invocation
x-workflow-name: support-ticket  # what kind of work (report grouping)
x-workflow-budget-usd: 0.05      # optional hard cap for this run
x-workflow-max-calls: 20         # optional

POST /v1/workflows/tkt-8812/outcome   {"outcome": "resolved", "success": true, "value_usd": 6.0}
```
The report gives per workflow type: runs, success rate, calls per run, cost per run, **cost per successful outcome** (failed and killed runs included, which is the number finance actually needs) and ROI.

## 3. Agent guards (runaway-cost protection)
| Guard | Behaviour |
|---|---|
| Run budget | `402 workflow_budget` once the run's spend reaches its cap |
| Call cap | `429 workflow_max_calls` |
| Loop detection | the same prompt repeated `WORKFLOW_LOOP_THRESHOLD` (4) times in a run → `429 workflow_loop` |
| Kill switch | `POST /admin/workflows/{id}/kill` or the dashboard button |
| Graceful degrade | past 80% of budget, the run is routed to the cheapest acceptable models (`x-gateway-degraded: workflow-budget`) |

State is shared via Redis, so a run spread across many pods is still one run.

## 4. Cache you can trust
* **Entity guard:** numbers, PII placeholders and quoted strings must match exactly ("order 1234" never gets the answer for "order 5678").
* **Freshness classes:** volatile topics (prices, "today", news) live 10 min, transactional (orders, accounts) 1 h, evergreen how-tos 7 days.
* **Source invalidation:** send `x-cache-tags: doc:refund-policy`. When the document changes, call `POST /v1/cache/invalidate {"tags":["doc:refund-policy"]}`.
* **Feedback:** `POST /v1/feedback {"request_id", "rating": "bad"}` deletes the cached entry and counts a false hit for that route.
* **Verified hits:** `CACHE_VERIFY_RATE` of semantic hits are re-answered fresh and judged for equivalence.
* **Adaptive thresholds:** a route whose measured false-hit rate exceeds 2% gets a stricter similarity threshold automatically.
* Tenants with redaction off never cache prompts that contain PII, so raw personal data is never persisted.

## 5. Data-residency routing + audit
```python
Tenant("team-research", pii_policy="self_hosted")          # PII may only touch the self-hosted model
Tenant("team-eu", allowed_regions=["eu", "local"])         # nothing leaves the EU / your servers
Tenant("bank", pii_policy="block")                         # PII requests are rejected (422)
```
* Provider regions come from `PROVIDER_REGIONS`; set them to match your contracts.
* Policies are **hard constraints applied before routing**. An explicitly requested model that violates policy gets `403 data_policy`.
* Every request logs the policy in force, the region it was processed in, and the decision. `/admin/compliance` **re-audits every logged request independently of the routing code**, and `/admin/compliance.csv` exports it for auditors.

---

## Architecture

```mermaid
flowchart LR
  A[Apps / agents · OpenAI SDK] -->|/v1/chat/completions| G
  subgraph G[Gateway · FastAPI async]
    direction TB
    au[auth] --> rl[rate limit + budget<br/>Redis Lua] --> wf[workflow guard<br/>budget · loops · kill]
    wf --> pii[PII detect / redact] --> pol[data-residency policy<br/>hard constraint]
    pol --> rt[router<br/>task × policy × judged quality × health]
    rt --> c{verified cache<br/>per-route threshold}
    c -- hit --> out[response · PII restored]
    c -- miss --> up[providers · fallback chain · circuit breaker] --> out
    out -.async.-> acc[cost + workflow accounting · usage log batcher · cache fill]
    out -.sampled.-> sh[shadow eval + LLM judge<br/>cache-hit verification]
    sh -.scores.-> rt
  end
  up --> P1[Anthropic] & P2[OpenAI] & P3[Gemini] & P4[Ollama / vLLM · self-hosted]
  G <--> R[(Redis · limits · spend · quality · workflows)]
  G <--> PG[(Postgres + pgvector · tenants · usage/audit · cache)]
  G --> O[OTel → Jaeger] & M[Prometheus → Grafana]
```

**Hot-path rules:** no request waits on a write (batched logs, async accounting). Every dependency has a latency budget (cache 8 ms, limiter 5 ms) and degrades rather than blocks. Reads and writes use separate DB pools. Dashboard aggregation runs in SQL, so the control plane can't stall the data plane. Evaluation runs in the background.

---

## Quick start

```bash
cp .env.example .env          # add provider keys if you have them; missing ones are mocked
docker compose up -d --build
```
| URL | |
|---|---|
| http://localhost:8080 | Dashboard (admin token `admin-dev`). Click **Simulate traffic** |
| http://localhost:8080/v1 | OpenAI-compatible API |
| http://localhost:3001 · :16686 · :9090 | Grafana · Jaeger · Prometheus |

No Docker? `pip install -r gateway/requirements.txt && cd gateway && uvicorn app.main:app --port 8080` runs with in-memory backends.

**Deploy to Vercel:** `vercel deploy --prod` from the repo root. `api/index.py` serves the gateway and dashboard as one Python function in *serverless mode*: lazy startup, background work finished before the response returns, and the simulator run in-process. State is in-memory per instance, so it suits demos. For production, use the Docker / Kubernetes stack (or point `REDIS_URL` / `DATABASE_URL` at managed Redis and Postgres). Never put provider keys on a public demo deployment.

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="gw-demo-support")
r = client.chat.completions.with_raw_response.create(
    model="auto", messages=[{"role": "user", "content": "How do I reset my password?"}],
    extra_headers={"x-workflow-id": "tkt-1", "x-workflow-name": "support-ticket"})
print(r.headers["x-gateway-model"], r.headers["x-gateway-cache"], r.headers["x-gateway-region"])
```

Demo tenants: `gw-demo-support` (balanced), `gw-demo-search` (cost-first, quality floor 0.95), `gw-demo-research` (PII → self-hosted only), `gw-demo-eu` (EU + local only).

---

## Measured results

Measured with mock upstreams (realistic latency, 2% injected failures, simulated judge) on one Windows laptop. The commands are below so you can reproduce or re-run with real keys.

**Feature run** (`/admin/simulate?n=900` → `python loadtest/feature_report.py`, ~1,950 requests incl. 150 agent runs):

| Metric | Result |
|---|---|
| Spend vs. all traffic on `claude-sonnet-5-5`, no cache | **81% lower** |
| Quality retained (traffic-weighted judge score, measured on 51% of traffic) | **95.0%** |
| Evaluation spend (cost of measuring quality) | ~13% of the savings, shown as net savings |
| Auto-demotion | `claude-haiku-5-5` (0.925) demoted for `team-search` (floor 0.95) only |
| Runaway agents stopped by loop detection | **25 / 25**, after 3 calls each |
| Support-ticket workflow | 67% success, ~3 calls/run, cost per success reported |
| Requests audited for data residency | 1,948, **0 violations**; all PII for the self-hosted tenant processed locally or from cache |

**Gateway overhead** (`python loadtest/benchmark.py`, out-of-process mock upstream, all features on). CI re-runs this benchmark on a clean `ubuntu-latest` runner on every push and publishes the numbers in the run summary.

| Setup | Concurrency | Success | p50 | p95 | p99 |
|---|---|---|---|---|---|
| Native, in-memory backends | 16 | 2000/2000 | **1.20 ms** | 4.44 ms | **5.64 ms** |
| Docker stack (Redis + Postgres/pgvector) | 8 | 1500/1500 | 4.95 ms | 8.08 ms | 15.98 ms |

The Docker p50 is mostly two network round trips (Redis ~1 ms, pgvector ~3 ms). Docker Desktop tails reflect VM CPU contention on the laptop (`gateway_event_loop_lag_seconds`). Re-run on Linux before quoting tails. `k6 run loadtest/k6.js` ramps to 1.2K req/s.

**Measure it with real models** (a few dollars of API credit):
```bash
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env       # the judge becomes live automatically
docker compose up -d --build
curl -X POST "localhost:8080/admin/simulate?n=300" -H "x-admin-token: admin-dev"
python loadtest/feature_report.py                 # quality-verified savings, cost per outcome, residency audit
ANTHROPIC_API_KEY=sk-ant-... python eval/judge_agreement.py   # how far to trust the judge
```

> Savings and quality numbers depend on your traffic, your baseline (`BASELINE_MODEL`) and your judge. With mocks they demonstrate the mechanism. With real keys, the same dashboards report real numbers.

---

## API reference (beyond OpenAI's)
| Endpoint | Purpose |
|---|---|
| `POST /v1/feedback` | thumbs up/down on a response (`request_id` from `x-gateway-request-id`) |
| `POST /v1/cache/invalidate` | drop cached answers derived from changed sources (by tag) |
| `POST /v1/workflows/{id}/outcome` · `GET /v1/workflows/{id}` | report / inspect an agent run |
| `GET /admin/quality` · `POST /admin/quality/reset` | quality matrix, savings-at-quality headline, cache safety |
| `GET /admin/workflows` · `POST /admin/workflows/{id}/kill` | cost per outcome, runs, kill switch |
| `GET /admin/compliance` · `GET /admin/compliance.csv` | residency report + per-request audit export |
| `GET /admin/overview` · `/admin/requests[/{id}]` · `/admin/tenants` | ops dashboard data, traces, tenants |

Response headers explain every decision: `x-gateway-model`, `-provider`, `-task`, `-cache`, `-similarity`, `-region`, `-data-route`, `-quality-demoted`, `-degraded`, `-fallbacks`, `-overhead-ms`, `-request-id`.

## Project layout
```
gateway/app/
  main.py          pipeline + OpenAI-compatible API + feature & admin APIs
  quality.py       judge, shadow evaluation, quality store, cache-safety stats
  workflows.py     workflow tracking, outcomes, budgets, loop detection, kill switch
  policy.py        data-residency decisions + independent audit
  router.py        task classification, policy/quality-aware routing, fallback chain
  cache.py         embedders, freshness, tags, entity guard, memory/pgvector stores
  kv.py            shared state (Redis or in-memory)
  limits.py · breaker.py · pii.py · store.py · stats.py · telemetry.py · providers/
dashboard/         single-file UI: overview, quality, workflows, residency, requests, tenants, playground
deploy/            Prometheus, Grafana, Kubernetes (Deployment, HPA, PDB)
loadtest/          benchmark.py, feature_report.py, k6.js, mock_upstream.py
eval/              cache-threshold evaluation, judge-agreement evaluation
gateway/tests/     46 tests (pytest; CI runs them in server and serverless mode)
api/index.py       Vercel entrypoint · .github/workflows/ci.yml  lint, tests, Linux benchmark, Docker build
```
Run tests: `cd gateway && pytest -q`

## Configuration
See `.env.example`. Key settings: provider keys, `REDIS_URL` / `DATABASE_URL`, `BASELINE_MODEL`, `JUDGE_MODEL`, `QUALITY_MIN_SAMPLES`, `CACHE_THRESHOLD`, `CACHE_VERIFY_RATE`, `WORKFLOW_LOOP_THRESHOLD`, `WORKFLOW_DEGRADE_AT`, `PROVIDER_REGIONS`, `ADMIN_TOKEN` (**change in production**). Per-tenant settings (routing policy, quality floor, shadow rate, PII policy, allowed regions, limits) are managed via the admin API or the dashboard.

## Known limitations
* Only `/v1/chat/completions` is proxied (text + tools). There's no image input or embeddings endpoint yet.
* The judge is an LLM. Its scores have known biases (length, position, self-preference): measure it with `eval/judge_agreement.py`, and judge with a different model family than the one being judged where possible.
* **Numbers in this README come from mock providers and a simulated judge.** They demonstrate the mechanisms; run with real keys to measure real savings and quality.
* The task classifier is heuristic, and PII name detection is pattern-based (swap in Presidio/NER for production).
* Loop detection matches repeated prompts exactly. Near-duplicate loops would need embedding similarity.
* When Redis is degraded, the local fallback limiter enforces per-worker rate limits but not monthly budgets.
