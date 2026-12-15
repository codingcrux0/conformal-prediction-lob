import numpy as np
import pytest
from test_forecasts import fake_csv, to_bytes
from test_trust import H, make_layer, stream

from suretick.conformal import CommitControl
from suretick.data.synthetic import generate, make_scenario
from suretick.experiment import prepare
from suretick.forecasts import ForecastError, read_forecasts
from suretick.online import OnlineFeatures
from suretick.stream import StreamConfig
from suretick.trust import STAND_DOWN, TrustConfig, replay


def test_commit_rule_ignores_a_lucky_prefix_of_tied_probabilities():
    rng = np.random.default_rng(0)
    n = 1500
    ctl = CommitControl(target=0.65, window=n, min_n=100)
    for _ in range(n):  # one constant top probability, the guess is right only half the time
        ctl.update(0.5, bool(rng.random() < 0.5), False)
    ctl.refresh()
    assert not ctl.commits(0.5)


def test_commit_rule_still_picks_a_cut_among_distinct_probabilities():
    rng = np.random.default_rng(1)
    n = 3000
    p = rng.uniform(0.4, 0.99, n)
    ctl = CommitControl(target=0.65, window=n, min_n=100)
    for pi in p:
        ctl.update(float(pi), bool(rng.random() < pi), False)
    ctl.refresh()
    ps, hit = np.array(ctl.p_hist), np.array(ctl.ok_hist, dtype=float)
    order = np.argsort(-ps, kind="stable")
    k = np.arange(1, n + 1)
    ok = (k >= 100) & (np.cumsum(hit[order]) >= ctl.goal * k)  # the rule as it was before tie handling
    assert ctl.lam == ps[order][np.flatnonzero(ok)[-1]]


def test_stress_reads_one_for_the_whole_stand_down():
    rng = np.random.default_rng(2)
    layer = make_layer(rng)
    probs, y = stream(1500, rng, flip_from=500)
    tr = replay(layer, probs, y, 0, len(y), H)
    down = tr.state == STAND_DOWN
    assert down.any()
    assert (tr.stress[down] >= 1.0).all()
    layer.state = STAND_DOWN
    assert layer.health()["stress"] >= 1.0


def test_online_features_do_not_alias_the_callers_buffers():
    bp, bs, ap, as_ = (np.array([100.0, 99.0]), np.array([5.0, 5.0]), np.array([101.0, 102.0]), np.ones(2))
    on = OnlineFeatures(levels=2, h=2, tick=1.0, ofi_window=2, depth_window=2, rv_window=2)
    on.update(bp, bs, ap, as_)
    bs[:] = 9.0  # the caller reuses its buffer in place
    on.update(bp, bs, ap, as_)
    np.testing.assert_array_equal(on.ofi[1], [4.0, 4.0])


def test_prepare_refuses_a_book_that_is_too_short():
    book = generate(make_scenario("both", n_steps=3000), seed=0)
    with pytest.raises(ValueError, match="book too short.*need .* rows, have 3000"):
        prepare(book, StreamConfig(), n_train=5800, n_cal=1990)


def test_n_sims_must_be_a_multiple_of_the_offset_groups():
    with pytest.raises(ValueError, match="n_sims.*multiple of 20"):
        TrustConfig(n_sims=45)
    TrustConfig(n_sims=40)


@pytest.mark.parametrize("col", ["move_ticks", "half_spread_ticks"])
def test_blank_economics_values_are_named_not_silently_dropped(col):
    df = fake_csv(n=3000)
    df[col] = df[col].astype(object)
    df.loc[10, col] = ""
    with pytest.raises(ForecastError, match=col):
        read_forecasts(to_bytes(df))
    assert read_forecasts(to_bytes(fake_csv(n=3000, with_econ=False)))[2] is None
