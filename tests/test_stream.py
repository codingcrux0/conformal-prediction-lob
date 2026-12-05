import numpy as np
import pytest

from suretick.experiment import prepare_synthetic
from suretick.stream import POLICIES, MaturityGate, StreamConfig, run_stream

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


@pytest.fixture(scope="module")
def recurring():
    return prepare_synthetic("recurring", seed=0, cfg=FAST)


def test_regime_bank_switches_back_fast_when_a_regime_returns(recurring):
    P = recurring
    at = {name: s for s, name in P.shifts}
    kw = dict(X=P.X, y=P.y, cfg=FAST, train=P.train, cal=P.cal, start=P.start)
    bank = run_stream(policy=POLICIES["regime_bank"], **kw)
    aware = run_stream(policy=POLICIES["shift_aware"], **kw)
    switches = bank.switches()
    assert len(switches) >= 2
    # A stored model is back in use within 1,000 steps (100 s) of each return, no refit needed.
    for name in ("return", "concept2"):
        assert any(at[name] <= e["t"] < at[name] + 1000 for e in switches), name
    window = slice(at["return"] + 1000, at["concept2"])
    acc = lambda r: float(np.mean(r.pred[window] == P.y[window]))  # noqa: E731
    assert acc(bank) > acc(aware) + 0.1


def test_scenario_shift_labels_are_unique():
    from suretick.data.synthetic import make_scenario

    labels = [n for _, n in make_scenario("recurring").shifts()]
    assert labels == ["concept", "return", "concept2"]
