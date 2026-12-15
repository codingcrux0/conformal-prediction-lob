import math

import numpy as np

from suretick.conformal import ACI, Calibrator, DensityRatio, lac_scores, prediction_sets


def test_q_hat_is_the_finite_sample_quantile():
    scores = np.arange(1, 101) / 100.0  # 0.01 .. 1.00
    for alpha in (0.05, 0.1, 0.2):
        k = math.ceil((100 + 1) * (1 - alpha))
        assert Calibrator(scores).q_hat(alpha) == scores[k - 1]
    assert Calibrator(scores).q_hat(0.0) == np.inf
    assert Calibrator(scores).q_hat(1.0) == -np.inf
    assert Calibrator(scores).q_hat(0.001) == np.inf  # needs more than n points


def test_unit_weights_equal_unweighted():
    rng = np.random.default_rng(0)
    s = rng.random(257)
    for alpha in (0.05, 0.1, 0.3):
        assert Calibrator(s).q_hat(alpha) == Calibrator(s, np.ones(257)).q_hat(alpha, 1.0)


def _toy(n, rng):
    """3-class data where the true probabilities are known."""
    logits = rng.normal(0, 1.5, (n, 3))
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in p])
    return p, y


def test_split_conformal_covers_at_target_rate():
    rng = np.random.default_rng(1)
    p_cal, y_cal = _toy(2000, rng)
    p_test, y_test = _toy(20000, rng)
    q = Calibrator(lac_scores(p_cal, y_cal)).q_hat(0.1)
    sets = prediction_sets(p_test, q)
    coverage = sets[np.arange(len(y_test)), y_test].mean()
    assert 0.885 <= coverage <= 0.92


def test_aci_restores_long_run_coverage_after_a_shift():
    """Calibrated on good predictions, tested on noisier ones: fixed alpha under-covers,
    ACI's long-run miss rate returns to alpha."""
    rng = np.random.default_rng(2)
    p_cal, y_cal = _toy(1000, rng)
    calib = Calibrator(lac_scores(p_cal, y_cal))
    p_test, _ = _toy(20000, rng)
    y_test = rng.integers(0, 3, 20000)  # labels no longer follow the model
    aci = ACI(alpha=0.1, gamma=0.01)
    misses_fixed, misses_aci = [], []
    for p, y in zip(p_test, y_test):
        misses_fixed.append(not prediction_sets(p[None], calib.q_hat(0.1))[0, y])
        misses_aci.append(not prediction_sets(p[None], calib.q_hat(aci.alpha_t))[0, y])
        aci.update(misses_aci[-1])
    assert np.mean(misses_fixed) > 0.2
    assert abs(np.mean(misses_aci) - 0.1) < 0.01


def test_density_ratio_upweights_regions_that_became_common():
    rng = np.random.default_rng(3)
    x_cal = rng.normal(0, 1, (2000, 1))
    x_now = rng.normal(1, 1, (2000, 1))
    w = DensityRatio().fit(x_cal, x_now)(np.array([[-2.0], [0.5], [3.0]]))
    assert w[0] < w[1] < w[2]
    # True ratio N(1,1)/N(0,1) at x = 0.5 is exp(0.5 - 0.5) = 1.
    assert 0.7 < w[1] < 1.4


def _stream(n, rng, overconfident_from=None):
    """Three-class forecasts whose top-guess probability p is right with chance p, or (after
    ``overconfident_from``) only with chance p - 0.25: the model suddenly overstates itself."""
    p_top = rng.uniform(0.34, 0.95, n)
    hit = rng.uniform(0, 1, n) < p_top - np.where(np.arange(n) >= (overconfident_from or n), 0.25, 0)
    probs = np.zeros((n, 3))
    probs[:, 0] = p_top
    probs[:, 1] = probs[:, 2] = (1 - p_top) / 2
    y = np.where(hit, 0, rng.integers(1, 3, n))
    return probs, y


def test_commits_keep_their_promise_even_when_the_model_turns_overconfident():
    from suretick.conformal import commit_decisions

    rng = np.random.default_rng(0)
    probs, y = _stream(60_000, rng, overconfident_from=30_000)
    commit = commit_decisions(probs, y, 0, len(y), h=10, target=0.65)
    right = probs.argmax(1) == y
    calm, after = slice(3000, 30_000), slice(36_000, 60_000)  # after a 5- and 10-min adjustment
    assert 0.63 <= right[calm][commit[calm]].mean() <= 0.75 and commit[calm].mean() > 0.8
    # Only forecasts above ~0.9 are still 65% right: it commits less, but keeps the promise.
    assert 0.63 <= right[after][commit[after]].mean() <= 0.75 and commit[after].mean() > 0.05
    naive = probs[30_000:, 0] >= 0.65  # a fixed confidence cut-off breaks after the change
    assert right[30_000:][naive].mean() < 0.6


def test_commits_resume_after_a_bad_spell():
    from suretick.conformal import commit_decisions

    rng = np.random.default_rng(1)
    probs, y = _stream(40_000, rng)
    y[10_000:15_000] = 2  # five minutes where every top guess is wrong
    commit = commit_decisions(probs, y, 0, len(y), h=10)
    assert commit[10_500:15_000].mean() < 0.05  # it stops acting while it is wrong
    assert commit[25_000:].mean() > 0.2  # and does not stay silent for good


def test_commit_decisions_never_look_ahead():
    from suretick.conformal import commit_decisions

    rng = np.random.default_rng(2)
    probs, y = _stream(8000, rng)
    base = commit_decisions(probs, y, 0, len(y), h=10)
    y2 = y.copy()
    y2[5000:] = (y2[5000:] + 1) % 3  # change every label from 5000 on
    other = commit_decisions(probs, y2, 0, len(y), h=10)
    assert (base[:5010] == other[:5010]).all()  # labels at 5000+ are unknown before 5010


def test_density_ratio_single_row_matches_the_batch_call():
    rng = np.random.default_rng(3)
    cal, now = rng.normal(size=(400, 4)), rng.normal(loc=0.6, size=(300, 4))
    dr = DensityRatio().fit(cal, now)
    extremes = [np.full((1, 4), 40.0), np.full((1, 4), -40.0)]  # where the weight is clipped
    probe = np.vstack([cal[:30], now[:30], *extremes])
    batch = dr(probe)
    rows = np.array([dr.row(x) for x in probe])
    np.testing.assert_allclose(rows, batch, rtol=1e-9)
