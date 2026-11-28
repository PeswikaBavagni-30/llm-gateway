"""Pick the semantic-cache similarity threshold from labelled question pairs.

A false hit (two different questions treated as the same) returns a WRONG answer.
A false miss only costs money. So we pick the lowest threshold whose precision
stays >= 0.99, which gives the most hits at near-zero wrong answers.

    python eval/cache_threshold.py            # hash embedder
    EMBEDDER=minilm python eval/cache_threshold.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gateway"))
from app.cache import make_embedder  # noqa: E402

SAME = [
    ("How do I reset my password?", "how can I reset my password"),
    ("How do I reset my password?", "What's the way to reset my password?"),
    ("What is your refund policy?", "what's the refund policy"),
    ("What is your refund policy?", "Can you explain your refund policy?"),
    ("How do I cancel my subscription?", "how can i cancel my subscription"),
    ("What are your support hours?", "When are your support hours?"),
    ("Do you ship internationally?", "Is international shipping available?"),
    ("How do I change my shipping address?", "how can I change my shipping address?"),
    ("How do I update my billing info?", "how can I update my billing information"),
    ("Where can I download my invoice?", "where do I download my invoice"),
    ("How long does delivery take?", "how long does delivery usually take?"),
    ("Can I change my username?", "is it possible to change my username"),
]
DIFFERENT = [
    ("How do I reset my password?", "How do I change my email address?"),
    ("What is your refund policy?", "What is your privacy policy?"),
    ("How do I cancel my subscription?", "How do I upgrade my subscription?"),
    ("What are your support hours?", "What is your support email?"),
    ("Do you ship internationally?", "Do you ship on weekends?"),
    ("How do I change my shipping address?", "How do I change my billing address?"),
    ("How long does delivery take?", "How long does a refund take?"),
    ("Can I change my username?", "Can I delete my account?"),
    ("Where can I download my invoice?", "Where can I download the mobile app?"),
    ("How do I update my billing info?", "How do I update the app?"),
    ("Is the product waterproof?", "Is the product dishwasher safe?"),
    ("What is 2 + 2?", "What is 2 + 3?"),
]


def main() -> None:
    e = make_embedder()
    sim = lambda a, b: float(e.embed(a) @ e.embed(b))
    pos = [sim(a, b) for a, b in SAME]
    neg = [sim(a, b) for a, b in DIFFERENT]
    print(f"embedder={type(e).__name__}  same-pairs={len(pos)}  different-pairs={len(neg)}\n")
    print(" thresh  precision  recall(hit rate on true repeats)")
    best = None
    for t in [x / 100 for x in range(50, 100)]:
        tp = sum(s >= t for s in pos)
        fp = sum(s >= t for s in neg)
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / len(pos)
        mark = ""
        if best is None and prec >= 0.99:
            best, mark = t, "  <- chosen"
        print(f"  {t:.2f}    {prec:6.2f}     {rec:6.2f}{mark}")
    print(f"\nhardest different pair: {max(neg):.3f}   weakest same pair: {min(pos):.3f}")
    print(f"recommended CACHE_THRESHOLD={best}")


if __name__ == "__main__":
    main()
