import numpy as np
from scipy.stats import ks_2samp

from suretick.monitors import CUSUM, KSMonitor, PageHinkley, calibrate_arl0, max_ks, mean_uncertainty


def test_max_ks_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(500, 3)), rng.normal(0.3, 1, size=(200, 3))
    stat, j = max_ks(np.sort(a, axis=0), b)
    expected = [ks_2samp(a[:, k], b[:, k]).statistic for k in range(3)]
    assert np.isclose(stat, max(expected)) and j == int(np.argmax(expected))


def _ar1(n, d, phi, rng):
    x = np.zeros((n, d))
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(size=d)
    return x


def test_ks_monitor_alarms_on_a_real_shift_not_on_the_same_process():
    rng = np.random.default_rng(1)
    ref = _ar1(4000, 3, 0.9, rng)
    mon = KSMonitor(ref, window=200, alpha=0.01, n_perm=300, persist=1, rng=rng)
    calm = _ar1(200, 3, 0.9, rng)
    shifted = calm + np.array([8.0, 0.0, 0.0])  # ~3.5 stationary std devs
    assert mon.check(calm)[0] < mon.threshold
    stat, feat, alarm = mon.check(shifted)
    assert alarm and feat == 0


def test_cusum_detects_a_mean_shift_quickly():
    rng = np.random.default_rng(2)
    c = CUSUM(mean=0.0, std=1.0, k=0.5, threshold=8.0)
    assert not any(c.update(x) for x in rng.normal(0, 1, 300))
    t = next(i for i, x in enumerate(rng.normal(2, 1, 300)) if c.update(x))
    assert t < 20


def test_page_hinkley_detects_more_errors():
    rng = np.random.default_rng(3)
    ph = PageHinkley(delta=0.005, threshold=60.0)
    assert not any(ph.update(x) for x in rng.random(2000) < 0.3)
    assert any(ph.update(x) for x in rng.random(500) < 0.8)


def test_arl_calibration_grows_with_threshold_and_hits_target():
    rng = np.random.default_rng(4)
    ref = rng.normal(size=5000)
    grid = np.linspace(1, 10, 19)
    H, arl = calibrate_arl0(CUSUM.vector_step(0.0, 1.0, 0.5), np.zeros(100), ref, 500, grid, 1, 100, rng)
    assert np.all(np.diff(arl) >= -1e-9)
    assert arl[np.searchsorted(grid, H)] >= 500
    # Textbook value: k = 0.5, h = 4 gives ARL0 of about 336 for N(0, 1).
    assert 250 < arl[np.searchsorted(grid, 4.0)] < 450


def test_baseline_uncertainty_raises_the_threshold():
    """Doubt about the baseline mean must make the alarm harder to trigger, never easier
    (averaging run lengths instead of rates got this backwards)."""
    rng = np.random.default_rng(5)
    ref = rng.normal(size=5000)
    grid = np.linspace(1, 15, 57)
    step = CUSUM.vector_step(0.0, 1.0, 0.5)
    H0, _ = calibrate_arl0(step, np.zeros(200), ref, 500, grid, 1, 200, np.random.default_rng(6))
    H1, _ = calibrate_arl0(step, np.zeros(200), ref, 500, grid, 1, 200, np.random.default_rng(6), mean_sd=0.2)
    assert H1 > H0


def test_mean_uncertainty_counts_disagreement_between_estimates():
    rng = np.random.default_rng(7)
    a, b = rng.normal(0, 1, 6000), rng.normal(0, 1, 2000)
    same = mean_uncertainty([a, b], 600)
    apart = mean_uncertainty([a, b + 0.5], 600)
    assert 0 < same < 0.1 and apart > 0.24


def _brute_force_arl0(step, init_state, ref_values, target_arl, grid, block, n_sims, rng, mean_sd, groups=20):
    """The original, slow formulation of ``calibrate_arl0`` (every grid value checked at every
    step), kept here to prove the fast one gives identical answers."""
    ref_values = np.asarray(ref_values, dtype=float)
    n, G = len(ref_values), len(grid)
    offset = np.repeat(rng.normal(0.0, mean_sd, groups), n_sims // groups)
    max_len = int(3 * target_arl)
    first = np.full((n_sims, G), float(max_len))
    alive = np.ones((n_sims, G), dtype=bool)
    idx = rng.integers(0, n, n_sims)
    state = init_state
    chunk = 4096
    for t0 in range(0, max_len, chunk):
        jumps = rng.random((chunk, n_sims)) < 1.0 / block
        fresh = rng.integers(0, n, (chunk, n_sims))
        for i in range(min(chunk, max_len - t0)):
            idx = np.where(jumps[i], fresh[i], (idx + 1) % n)
            state, stat = step(state, ref_values[idx] + offset)
            cross = alive & (stat[:, None] > grid[None, :])
            if cross.any():
                first[cross] = t0 + i + 1
                alive &= ~cross
        if not alive[:, -1].any():
            break
    arl = 1.0 / (1.0 / first.reshape(groups, -1, G).mean(axis=1)).mean(axis=0)
    ok = np.nonzero(arl >= target_arl)[0]
    return float(grid[ok[0]] if len(ok) else grid[-1]), arl


def test_fast_threshold_calibration_matches_the_brute_force_one():
    scores = np.random.default_rng(0).beta(2, 3, 800)
    grid = np.linspace(0.5, 30, 60)
    step = CUSUM.vector_step(scores.mean(), scores.std(), 1.0)
    kw = dict(target_arl=1500, grid=grid, block=50, n_sims=40, mean_sd=0.04)
    fast = calibrate_arl0(step, np.zeros(40), scores, rng=np.random.default_rng(5), **kw)
    slow = _brute_force_arl0(step, np.zeros(40), scores, rng=np.random.default_rng(5), **kw)
    assert fast[0] == slow[0]
    np.testing.assert_array_equal(fast[1], slow[1])


def test_max_ks_matches_the_check_at_every_point_of_both_samples():
    """The fast form (look only at the points of the small sample) gives the very same statistic."""
    from suretick.monitors import max_ks

    def every_point(ref_sorted, cur):
        n, m = len(ref_sorted), len(cur)
        best, arg = 0.0, 0
        for j in range(cur.shape[1]):
            a, b = ref_sorted[:, j], np.sort(cur[:, j])
            grid = np.concatenate([a, b])
            d = np.max(np.abs(np.searchsorted(a, grid, "right") / n - np.searchsorted(b, grid, "right") / m))
            if d > best:
                best, arg = float(d), j
        return best, arg

    rng = np.random.default_rng(0)
    for t in range(300):
        n, m, f = int(rng.integers(1, 300)), int(rng.integers(1, 300)), int(rng.integers(1, 4))
        if t % 3 == 0:
            ref, cur = rng.normal(size=(n, f)), rng.normal(rng.normal(), 1, size=(m, f))
        elif t % 3 == 1:  # many repeated values
            ref, cur = rng.integers(0, 6, (n, f)).astype(float), rng.integers(0, 8, (m, f)).astype(float)
        else:
            ref, cur = np.round(rng.normal(size=(n, f)), 1), np.round(rng.normal(0.3, 1, (m, f)), 1)
        ref_sorted = np.sort(ref, axis=0)
        assert max_ks(ref_sorted, cur) == every_point(ref_sorted, cur)
