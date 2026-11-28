"""Synthetic but realistic traffic for /admin/simulate and the benchmark.

Mix modelled on a support + internal-tools workload:
  ~35% repeat FAQs with paraphrases (what semantic caching is for)
  ~15% near-duplicates that MUST NOT hit (different order numbers)
  ~50% unique simple / code / reasoning requests generated combinatorially
  plus some prompts carrying PII.
"""
from __future__ import annotations

import asyncio
import random

import httpx

FAQ = [
    ["How do I reset my password?", "how can I reset my password", "How do I reset my password please?",
     "What's the way to reset my password?"],
    ["What is your refund policy?", "what's the refund policy", "Can you explain your refund policy?"],
    ["How do I cancel my subscription?", "how can i cancel my subscription", "How do I cancel my subscription?"],
    ["What are your support hours?", "what are the support hours", "When are your support hours?"],
    ["How do I change my shipping address?", "how can I change my shipping address?"],
    ["Do you ship internationally?", "do you ship internationally", "Is international shipping available?"],
]
LANGS = ["python", "typescript", "go", "java", "rust", "sql"]
CODE_TASKS = ["parse a CSV file", "retry an HTTP call with backoff", "deduplicate a list", "validate an email",
              "paginate API results", "debounce a function", "merge two sorted arrays", "read a large file lazily"]
SYSTEMS = ["Kafka", "RabbitMQ", "Postgres", "MongoDB", "Redis", "DynamoDB", "gRPC", "REST", "GraphQL"]
USES = ["event sourcing", "a payments ledger", "real-time analytics", "a mobile backend", "IoT telemetry"]
TOPICS = ["unit testing", "code review", "remote onboarding", "API versioning", "incident postmortems",
          "feature flags", "observability", "data retention", "on-call rotations", "dark launches"]
PII = [
    "Hi, my name is Priya Sharma, email priya.sharma@example.com, phone 415-555-0134. Where is my order?",
    "I am Rahul and my card 4111 1111 1111 1111 was charged twice, call me at +1 650 555 0199.",
    "Please update the account for jane.doe@example.org, my new number is (212) 555-0147.",
]
KEYS = ["gw-demo-support", "gw-demo-support", "gw-demo-search", "gw-demo-search", "gw-demo-research", "gw-demo-eu"]


def sample() -> tuple[str, str, bool]:
    r = random.random()
    if r < 0.35:
        prompt = random.choice(random.choice(FAQ))
    elif r < 0.50:
        prompt = f"What is the status of order {random.randint(10000, 99999)}?"
    elif r < 0.65:
        prompt = f"Write a {random.choice(LANGS)} function to {random.choice(CODE_TASKS)}."
    elif r < 0.78:
        a, b = random.sample(SYSTEMS, 2)
        prompt = f"Compare the trade-offs of {a} and {b} for {random.choice(USES)}."
    elif r < 0.95:
        prompt = f"Give me {random.randint(3, 7)} tips about {random.choice(TOPICS)} for a team of {random.randint(4, 40)}."
    else:
        prompt = random.choice(PII)
    return prompt, random.choice(KEYS), random.random() < 0.4


async def _post(c, key, prompt, headers=None, stream=False):
    body = {"model": "auto", "messages": [{"role": "user", "content": prompt}], "stream": stream}
    h = {"Authorization": f"Bearer {key}", **(headers or {})}
    try:
        if stream:
            async with c.stream("POST", "/v1/chat/completions", json=body, headers=h) as r:
                async for _ in r.aiter_lines():
                    pass
                return r.status_code
        return (await c.post("/v1/chat/completions", json=body, headers=h)).status_code
    except httpx.HTTPError:
        return 0


TICKET_STEPS = ["Classify this customer ticket: {issue}", "Find the relevant help article for: {issue}",
                "Draft a friendly reply for: {issue}", "Check the draft reply for tone and accuracy: {issue}"]
ISSUES = ["app crashes on login", "double charge on card", "cannot export report", "password reset email missing",
          "late delivery", "wrong invoice amount", "2FA code not arriving", "account locked"]


async def support_ticket(c, sem) -> None:
    """A multi-step agent run that ends with a business outcome."""
    wid = f"tkt-{random.randint(10**8, 10**9)}"
    issue = random.choice(ISSUES)
    h = {"x-workflow-id": wid, "x-workflow-name": "support-ticket", "x-workflow-budget-usd": "0.05"}
    for step in TICKET_STEPS[:random.randint(2, 4)]:
        async with sem:
            await _post(c, "gw-demo-support", step.format(issue=issue) + f" (ticket {wid})", h)
    resolved = random.random() < 0.72
    await c.post(f"/v1/workflows/{wid}/outcome", headers={"Authorization": "Bearer gw-demo-support"},
                 json={"outcome": "resolved" if resolved else "escalated", "success": resolved,
                       "value_usd": 6.0 if resolved else 0.0})


async def runaway_agent(c, sem) -> None:
    """A buggy agent that keeps issuing the same call; the gateway should stop it."""
    wid = f"agent-{random.randint(10**8, 10**9)}"
    h = {"x-workflow-id": wid, "x-workflow-name": "research-agent", "x-workflow-budget-usd": "0.02"}
    for _ in range(8):
        async with sem:
            code = await _post(c, "gw-demo-search", f"Search for the latest pricing page of vendor {wid}", h)
        if code in (402, 429):
            break


async def run_traffic(base_url: str, n: int, concurrency: int = 8, keys: list[str] | None = None,
                      transport=None) -> None:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=60, transport=transport) as c:
        async def one():
            prompt, key, stream = sample()
            key = random.choice(keys) if keys else key
            async with sem:
                await _post(c, key, prompt, stream=stream)
        jobs = [one() for _ in range(n)]
        if not keys:  # simulator mode: add agent workflows
            jobs += [support_ticket(c, sem) for _ in range(max(1, n // 12))]
            jobs += [runaway_agent(c, sem) for _ in range(max(1, n // 60))]
        await asyncio.gather(*jobs)
