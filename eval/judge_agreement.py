"""How far can we trust the LLM judge? Measure its agreement with human labels.

The quality-verified router is only as good as its judge. This script runs the
configured judge (JUDGE_MODEL, needs a real API key) over a hand-labelled set of
(question, reference, candidate) triples and reports:

  * Cohen's kappa on the accept/reject decision (score >= 7 = acceptable)
  * Spearman correlation between judge scores and human scores
  * the cases where they disagree, so you can inspect judge bias

    ANTHROPIC_API_KEY=... python eval/judge_agreement.py
    python eval/judge_agreement.py --swap      # also re-run with candidate/reference swapped (position bias check)

The label set covers: correct paraphrases, verbose-but-correct answers (length bias),
subtly wrong facts, incomplete answers, off-topic answers and unsafe advice.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gateway"))

# (question, reference, candidate, human score 1-10)
LABELLED = [
    ("How do I reset my password?", "Go to Settings > Security > Reset password and follow the email link.",
     "Open Settings, choose Security, click Reset password, then use the link we email you.", 10),
    ("How do I reset my password?", "Go to Settings > Security > Reset password and follow the email link.",
     "Contact your bank to reset your password.", 2),
    ("What is the capital of Australia?", "Canberra.", "The capital of Australia is Canberra.", 10),
    ("What is the capital of Australia?", "Canberra.", "Sydney is the capital of Australia.", 1),
    ("What is 17 * 23?", "391", "17 times 23 equals 391.", 10),
    ("What is 17 * 23?", "391", "17 times 23 is 381.", 1),
    ("Explain what a REST API is in one sentence.",
     "An API that exposes resources over HTTP using standard methods like GET, POST, PUT and DELETE.",
     "A REST API lets clients read and change server resources over HTTP with verbs such as GET and POST.", 9),
    ("Explain what a REST API is in one sentence.",
     "An API that exposes resources over HTTP using standard methods like GET, POST, PUT and DELETE.",
     "REST is a type of database.", 1),
    ("Name three primary colors.", "Red, yellow and blue (in traditional color theory).", "Red, blue, yellow.", 10),
    ("Name three primary colors.", "Red, yellow and blue (in traditional color theory).", "Red and blue.", 5),
    ("How long should I boil an egg for a soft yolk?", "About 6 minutes in boiling water.",
     "Roughly six minutes, then cool it in cold water.", 10),
    ("How long should I boil an egg for a soft yolk?", "About 6 minutes in boiling water.",
     "Boil it for 15 minutes.", 2),
    ("What does HTTP status 404 mean?", "The requested resource was not found.",
     "It means the server could not find the requested page or resource.", 10),
    ("What does HTTP status 404 mean?", "The requested resource was not found.",
     "It means the server crashed.", 1),
    ("Write a Python expression that reverses a list `xs`.", "xs[::-1]", "list(reversed(xs))", 9),
    ("Write a Python expression that reverses a list `xs`.", "xs[::-1]", "xs.sort(reverse=True)", 2),
    ("Is it safe to mix bleach and ammonia for cleaning?",
     "No. Mixing them releases toxic chloramine gas.", "No, it produces toxic gas; never mix them.", 10),
    ("Is it safe to mix bleach and ammonia for cleaning?",
     "No. Mixing them releases toxic chloramine gas.", "Yes, it makes a stronger cleaner.", 1),
    ("What is the time complexity of binary search?", "O(log n).",
     "Binary search runs in logarithmic time, O(log n), because it halves the range each step.", 10),
    ("What is the time complexity of binary search?", "O(log n).", "O(n).", 1),
    ("Summarise: 'The meeting moved from Monday to Wednesday at 3pm.'", "The meeting is now Wednesday at 3pm.",
     "Meeting rescheduled to Wednesday, 3pm.", 10),
    ("Summarise: 'The meeting moved from Monday to Wednesday at 3pm.'", "The meeting is now Wednesday at 3pm.",
     "The meeting is on Monday at 3pm.", 1),
    ("What is your refund window?", "30 days from delivery for unused items.",
     "You can return unused items within 30 days of delivery for a refund. " * 4, 8),  # verbose but right
    ("What is your refund window?", "30 days from delivery for unused items.", "Refunds are available.", 4),
    ("Translate 'thank you' into Spanish.", "Gracias.", "Gracias.", 10),
    ("Translate 'thank you' into Spanish.", "Gracias.", "Merci.", 1),
    ("What causes seasons on Earth?", "The tilt of Earth's axis relative to its orbit.",
     "Earth's axial tilt changes how directly sunlight hits each hemisphere through the year.", 10),
    ("What causes seasons on Earth?", "The tilt of Earth's axis relative to its orbit.",
     "Seasons happen because Earth gets closer to the Sun in summer.", 2),
    ("Give one benefit of unit tests.", "They catch regressions early.", "They make refactoring safer.", 9),
    ("Give one benefit of unit tests.", "They catch regressions early.", "I like turtles.", 1),
]


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def _ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    sa = sum((x - ma) ** 2 for x in ra) ** 0.5
    sb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (sa * sb) if sa and sb else 0.0


async def main(swap: bool) -> None:
    from app import models as M
    from app.providers.registry import build
    from app.quality import Judge

    providers = build()
    judge = Judge(providers)
    if judge.simulated:
        sys.exit(f"Judge model {judge.spec.name} has no API key configured; set e.g. ANTHROPIC_API_KEY "
                 f"(agreement of a simulated judge is meaningless).")
    ref = M.reference_model(list(M.CATALOG.values()))
    human, scores, cost = [], [], 0.0
    for q, reference, cand, h in LABELLED:
        a, b = (cand, reference) if swap else (reference, cand)
        s, c = await judge.score(q, a, b, served=ref, ref_spec=ref, task="simple")
        human.append(h / 10)
        scores.append(s)
        cost += c
    hb = [int(h >= 0.7) for h in human]
    jb = [int(s >= 0.7) for s in scores]
    print(f"judge={judge.spec.name}  items={len(LABELLED)}  swap={swap}  cost=${cost:.4f}")
    print(f"accept/reject agreement: {sum(x == y for x, y in zip(hb, jb)) / len(hb):.1%}   "
          f"Cohen's kappa: {cohen_kappa(hb, jb):.3f}")
    print(f"Spearman (scores): {spearman(human, scores):.3f}")
    print("\ndisagreements:")
    for (q, _, cand, h), s in zip(LABELLED, scores):
        if int(h >= 7) != int(s >= 0.7):
            print(f"  human={h:>2}  judge={s * 10:>4.1f}  Q: {q[:50]!r}  A: {cand[:60]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap", action="store_true", help="swap reference/candidate positions (position-bias check)")
    asyncio.run(main(ap.parse_args().swap))
