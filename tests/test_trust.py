import numpy as np
import pytest

from suretick.trust import ACT, HOLD, STAND_DOWN, TrustConfig, TrustLayer, replay

H = 10
FAST = dict(arl0=3000, n_sims=40, seed=0)  # small thresholds so tests run in seconds


def stream(n, rng, flip_from=None, back_at=None, lost_from=None):
    """A fake, well-calibrated forecaster: it guesses a class with a confidence that matches how
    often it is right. From ``flip_from`` the market inverts what it says (up<->down), from
    ``lost_from`` the price ignores it, and from ``back_at`` it is right again."""
    guess = rng.integers(0, 3, n)
    conf = rng.uniform(0.5, 0.9, n)
    other = (guess + rng.integers(1, 3, n)) % 3
    y = np.where(rng.random(n) < conf, guess, other)
    idx = np.arange(n)
    if flip_from is not None:
        broken = idx >= flip_from
        if back_at is not None:
            broken &= idx < back_at
        y = np.where(broken, np.array([2, 1, 0])[y], y)
    if lost_from is not None:
        y = np.where(idx >= lost_from, rng.integers(0, 3, n), y)
    probs = np.tile(((1 - conf) / 2)[:, None], (1, 3))
    probs[idx, guess] = conf
    return probs, y


def make_layer(rng, **kw):
    probs, y = stream(2000, rng)
    return TrustLayer(TrustConfig(**{**FAST, **kw})).calibrate(probs, y)


def run(layer, probs, y, start=0):
    return replay(layer, probs, y, start, len(y), H)


def test_calibrate_rejects_bad_input():
    rng = np.random.default_rng(0)
    probs, y = stream(1000, rng)
    layer = TrustLayer(TrustConfig(**FAST))
    with pytest.raises(ValueError, match="200"):
        layer.calibrate(probs[:100], y[:100])
    with pytest.raises(ValueError, match="same length"):
        layer.calibrate(probs, y[:-1])
    bad = probs.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        layer.calibrate(bad, y)
    with pytest.raises(ValueError, match="sum to 1"):
        layer.calibrate(probs * 2, y)
    with pytest.raises(ValueError, match="class numbers"):
        layer.calibrate(probs, y - 5)
    with pytest.raises(RuntimeError, match="calibrate"):
        layer.decide(probs[0])


def test_decision_is_complete_and_consistent():
    rng = np.random.default_rng(1)
    layer = make_layer(rng)
    probs, _ = stream(300, rng)
    for p in probs:
        d = layer.decide(p)
        assert d.action in (ACT, HOLD, STAND_DOWN)
        assert d.prediction == int(np.argmax(p)) and d.confidence == pytest.approx(p.max())
        assert d.state == "healthy" and d.reason
        assert (d.side is not None) == (d.action == ACT)
        if d.action == ACT:
            assert d.committed and d.side == ("pull_ask" if d.prediction == 2 else "pull_bid")
            assert d.prediction in (0, 2)
    with pytest.raises(ValueError, match="3 class"):
        layer.decide(np.array([0.5, 0.5]))


def test_forecasts_cannot_pile_up_without_labels():
    layer = make_layer(np.random.default_rng(20), max_pending=50)
    p = np.array([0.2, 0.2, 0.6])
    for _ in range(50):
        layer.decide(p)
    with pytest.raises(RuntimeError, match="observe"):
        layer.decide(p)
    layer.observe(0, 2)
    layer.decide(p)


def test_labels_must_arrive_in_order_and_once():
    rng = np.random.default_rng(2)
    layer = make_layer(rng)
    p = np.array([0.2, 0.2, 0.6])
    a, b = layer.decide(p), layer.decide(p)
    with pytest.raises(ValueError, match="in order"):
        layer.observe(b.t, 2)
    layer.observe(a.t, 2)
    with pytest.raises(KeyError):
        layer.observe(a.t, 2)
    with pytest.raises(ValueError, match="label must be"):
        layer.observe(b.t, 7)
    layer.observe(b.t, 0)


def test_a_decision_never_depends_on_a_label_that_has_not_matured():
    """Scramble every label from row k on: decisions up to row k + H must not change."""
    rng = np.random.default_rng(3)
    probs, y = stream(5000, rng, flip_from=2500)
    k = 3000
    y_bad = y.copy()
    y_bad[k:] = np.random.default_rng(9).integers(0, 3, len(y) - k)
    a = run(make_layer(np.random.default_rng(4)), probs, y)
    b = run(make_layer(np.random.default_rng(4)), probs, y_bad)
    assert (a.action[: k + H] == b.action[: k + H]).all()
    assert (a.side[: k + H] == b.side[: k + H]).all()
    assert (a.action != b.action).any()  # (the check has teeth: later decisions do differ)


def test_a_healthy_model_is_left_alone():
    rng = np.random.default_rng(5)
    layer = make_layer(rng, arl0=20_000)
    probs, y = stream(6000, rng)
    tr = run(layer, probs, y)
    assert tr.standing_down.mean() < 0.15
    assert tr.acting.mean() > 0.2
    assert layer.health()["adaptations"] == 0


def test_an_inverted_model_is_stood_down_quickly_then_remapped():
    rng = np.random.default_rng(6)
    layer = make_layer(rng)
    probs, y = stream(9000, rng, flip_from=3000)
    tr = run(layer, probs, y)
    downs = [e for e in tr.events if e["type"] == "stand_down"]
    adapted = [e for e in tr.events if e["type"] == "adapted"]
    assert downs and 3000 <= downs[0]["t"] < 3000 + 500, downs
    assert adapted and adapted[0]["t"] > downs[0]["t"]
    # While standing down no action is issued; afterwards the remapped model acts, and is right.
    sd = (tr.action == STAND_DOWN) & (np.arange(len(y)) < adapted[0]["t"])
    assert sd[downs[0]["t"] + 1 : adapted[0]["t"]].all()
    late = np.arange(len(y)) >= adapted[0]["t"] + 500
    acts = late & (tr.side != 0)
    assert acts.sum() > 100
    taken = np.where(tr.side[acts] == 1, 2, 0)
    assert (taken == y[acts]).mean() > 0.6


def test_the_remap_is_not_adopted_when_the_signal_is_gone():
    rng = np.random.default_rng(7)
    layer = make_layer(rng)
    probs, y = stream(9000, rng, lost_from=3000)
    tr = run(layer, probs, y)
    assert any(e["type"] == "stand_down" for e in tr.events)
    assert not any(e["type"] == "adapted" for e in tr.events)
    assert tr.standing_down[-3000:].mean() > 0.9
    assert (tr.side[-3000:] == 0).mean() > 0.9


def test_stand_down_only_mode_never_remaps():
    rng = np.random.default_rng(8)
    layer = make_layer(rng, adapt=False)
    probs, y = stream(8000, rng, flip_from=3000)
    tr = run(layer, probs, y)
    assert not any(e["type"] == "adapted" for e in tr.events)
    assert tr.standing_down[4000:].all()


def test_trust_returns_when_the_market_goes_back_to_what_the_model_knows():
    rng = np.random.default_rng(10)
    layer = make_layer(rng, adapt=False)
    probs, y = stream(12_000, rng, flip_from=3000, back_at=7000)
    tr = run(layer, probs, y)
    rec = [e for e in tr.events if e["type"] == "recovered"]
    assert rec and 7000 <= rec[0]["t"] < 7000 + 3000
    assert tr.acting[rec[0]["t"] + 500 :].mean() > 0.2


def test_a_remapped_model_hands_back_when_the_raw_model_is_right_again():
    rng = np.random.default_rng(11)
    layer = make_layer(rng)
    probs, y = stream(16_000, rng, flip_from=3000, back_at=9000)
    tr = run(layer, probs, y)
    kinds = [e["type"] for e in tr.events]
    assert "adapted" in kinds
    assert kinds.index("recovered") > kinds.index("adapted")
    assert tr.state[-1] == "healthy"


def test_recalibrate_clears_a_stand_down():
    rng = np.random.default_rng(12)
    layer = make_layer(rng, adapt=False)
    probs, y = stream(5000, rng, flip_from=2000)
    tr = run(layer, probs, y)
    assert tr.state[-1] == "stand_down"
    new_probs, new_y = stream(2000, rng)  # the firm retrained: fresh out-of-sample forecasts
    layer.recalibrate(new_probs, new_y)
    d = layer.decide(new_probs[0])
    assert d.state == "healthy" and d.action != STAND_DOWN
    assert any(e["type"] == "recalibrated" for e in layer.events)


def test_replay_skips_unknown_labels_and_reports_shapes():
    rng = np.random.default_rng(13)
    layer = make_layer(rng)
    probs, y = stream(1500, rng)
    y[400:420] = -1
    tr = run(layer, probs, y)
    n = len(y)
    assert len(tr.action) == len(tr.state) == len(tr.side) == len(tr.stress) == n
    assert set(tr.action) <= {ACT, HOLD, STAND_DOWN}


def test_two_class_model_with_its_own_class_numbers():
    rng = np.random.default_rng(14)
    n = 3000
    y = rng.integers(0, 2, n)
    right = rng.random(n) < 0.8
    p1 = np.where(right == (y == 1), rng.uniform(0.6, 0.9, n), rng.uniform(0.1, 0.4, n))
    probs = np.c_[1 - p1, p1]
    cfg = TrustConfig(**FAST, up_class=1, down_class=0)
    layer = TrustLayer(cfg).calibrate(probs[:1500], y[:1500])
    tr = run(layer, probs[1500:], y[1500:])
    assert set(tr.side) <= {-1, 0, 1}
    assert (tr.side != 0).any()


def test_health_reports_a_snapshot():
    rng = np.random.default_rng(15)
    layer = make_layer(rng)
    h = layer.health()
    assert h["state"] == "healthy" and 0 <= h["stress"] < 1
    assert {"recent_error", "baseline_error", "coverage", "alpha_t", "stand_downs", "adaptations"} <= set(h)


def test_the_layer_can_be_imported_from_the_package_root():
    import suretick
    from suretick import trust

    assert suretick.TrustLayer is trust.TrustLayer and suretick.TrustConfig is trust.TrustConfig
    with pytest.raises(AttributeError):
        suretick.NotAThing  # noqa: B018
