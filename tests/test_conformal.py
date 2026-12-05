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
