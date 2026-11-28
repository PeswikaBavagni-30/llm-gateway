"""Statistical behaviour of quality-verified routing: confidence-gated demotion, decay/recovery,
background re-probing, and judge-agreement metrics."""
import asyncio
import os
import random
import sys

os.environ.setdefault("MOCK_LATENCY_SCALE", "0.01")

from app import models as M
from app.kv import MemoryKV
from app.providers.registry import build
from app.quality import Judge, QualityStore, probe_demoted

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "eval"))
from judge_agreement import cohen_kappa, spearman  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def test_borderline_noise_does_not_demote():
    q = QualityStore(MemoryKV())
    rng = random.Random(7)
    for _ in range(15):  # true quality 0.80 (right at the floor) with judge noise
        run(q.record("simple", "m", min(1, max(0, rng.gauss(0.80, 0.1)))))
    assert not q.demoted("simple", "m", 0.80)


def test_clear_evidence_demotes():
    q = QualityStore(MemoryKV())
    for s in [0.55, 0.6, 0.5, 0.58, 0.62, 0.57, 0.6, 0.52, 0.59, 0.61, 0.56, 0.58, 0.6]:
        run(q.record("simple", "m", s))
    assert q.demoted("simple", "m", 0.80)
    lo, hi = q.interval("simple", "m")
    assert lo < 0.58 < hi < 0.80


def test_too_few_samples_never_demote():
    q = QualityStore(MemoryKV())
    for _ in range(5):
        run(q.record("simple", "m", 0.1))
    assert not q.demoted("simple", "m", 0.80)


def test_decay_lets_improved_model_recover():
    q = QualityStore(MemoryKV())
    for _ in range(40):
        run(q.record("code", "m", 0.5))
    assert q.demoted("code", "m", 0.8)
    for _ in range(400):  # model got better (new version / provider fix)
        run(q.record("code", "m", 0.95))
    assert not q.demoted("code", "m", 0.8)
    assert q.estimate("code", "m") > 0.9


def test_probe_records_score_for_demoted_model():
    providers = build()
    q = QualityStore(MemoryKV())
    cand, ref = M.get("llama-3.1-8b"), M.get("claude-opus-5-5")
    run(probe_demoted(providers=providers, judge=Judge(providers), store=q,
                      messages=[{"role": "user", "content": "hello"}], candidate=cand, task="simple", ref_spec=ref))
    assert ("simple", "llama-3.1-8b") in q.snap


def test_agreement_metrics():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert abs(cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) + 1.0) < 1e-9
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
