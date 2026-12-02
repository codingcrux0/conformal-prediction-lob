import numpy as np
import pytest

from lobcp.experiment import prepare_synthetic
from lobcp.stream import POLICIES, MaturityGate, StreamConfig, run_stream

FAST = StreamConfig(n_perm=100, arl0=20_000)


def test_maturity_gate_never_releases_early():
    gate = MaturityGate(h=10)
    for t in range(100):
        for tp in gate.pop_ready(t):
            assert tp + 10 <= t
        gate.push(t)


def test_embargo_must_cover_the_horizon():
    with pytest.raises(ValueError):
        StreamConfig(h=10, embargo=5)


@pytest.fixture(scope="module")
def both():
    return prepare_synthetic("both", seed=0, cfg=FAST)


def test_static_policy_runs_and_records_sets(both):
    r = run_stream(both.X, both.y, POLICIES["static"], FAST, both.train, both.cal, both.start)
    calm = np.arange(r.start, both.shifts[0][0])  # before the first shift
    assert r.events == []
    assert r.sets[calm].any(axis=1).mean() > 0.95
    assert 0.85 < r.sets[calm, both.y[calm]].mean() < 0.95


def test_shift_aware_refits_after_concept_shift_using_matured_labels(both):
    r = run_stream(both.X, both.y, POLICIES["shift_aware"], FAST, both.train, both.cal, both.start)
    concept_at = dict((n, s) for s, n in both.shifts)["concept"]
    refits = r.refits()
    assert any(e["t"] > concept_at and e["kind"] == "cusum" for e in refits)
    for e in refits:  # every refit happened refit_delay steps after its trigger
        assert e["t"] - e["trigger"] >= FAST.refit_delay
    cov = r.sets[np.arange(r.start, r.end), both.y[r.start : r.end]].mean()
    assert abs(cov - 0.9) < 0.02
