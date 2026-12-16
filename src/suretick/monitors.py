"""Shift monitors and the procedures that set their alarm thresholds.

Feature monitors watch P(x), the inputs only:
* ``KSMonitor``: largest per-feature Kolmogorov-Smirnov distance between a reference sample
  and the latest window.
* ``DomainAUCMonitor``: can a classifier tell the latest window from the reference? AUC near
  0.5 means "no", near 1 means "clearly different" (catches multivariate changes).

Performance monitors watch the model's mistakes on matured labels:
* ``CUSUM`` on conformal nonconformity scores (ours).
* ``PageHinkley`` on 0/1 errors (a baseline).

Order book data are autocorrelated, so textbook p-values (which assume independent rows)
raise far too many alarms (``scripts/check_calibration.py`` measures how many). Thresholds
here come from the reference data itself: a moving-block, split-half permutation null for
the feature monitors, and a block bootstrap of run lengths (target ARL0 = average steps
between false alarms) for the performance monitors.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------- feature (P(x))


def max_ks(ref_sorted: np.ndarray, cur: np.ndarray) -> tuple[float, int]:
    """Largest two-sample KS statistic over features, and which feature it was.

    ``ref_sorted`` must be sorted column-wise (sorted once, reused every check).
    """
    n, m = len(ref_sorted), len(cur)
    best, arg = 0.0, 0
    cur_sorted = np.sort(cur, axis=0)
    for j in range(cur.shape[1]):
        a, b = ref_sorted[:, j], cur_sorted[:, j]
        # Between two points of ``b`` its CDF is flat and the reference CDF only rises, so the largest gap
        # sits at a point of ``b``: just before it or at it. That is the same answer as checking every point
        # of both samples, with about n/m times fewer lookups.
        d = max(
            np.max(np.abs(np.searchsorted(a, b, "right") / n - np.searchsorted(b, b, "right") / m)),
            np.max(np.abs(np.searchsorted(a, b, "left") / n - np.searchsorted(b, b, "left") / m)),
        )
        if d > best:
            best, arg = float(d), j
    return best, arg


def naive_ks_threshold(n: int, m: int, d: int, alpha: float) -> float:
    """Textbook threshold: asymptotic KS critical value, Bonferroni over d features.
    Assumes independent rows; kept only to show how badly that over-alarms."""
    c = math.sqrt(-0.5 * math.log(alpha / d / 2))
    return c * math.sqrt((n + m) / (n * m))


def _split_half_draw(n_rows: int, window: int, n_ref: int | None, rng):
    """One draw of the null distribution for a feature monitor.

    The reference period is cut into two halves. The fake "current window" is a contiguous
    window at a random offset in one half; the fake reference is the *other* half (or a
    contiguous chunk of ``n_ref`` rows from it).

    * A whole contiguous window keeps its own autocorrelation, which is what makes a live
      window look "different" by chance.
    * Comparing across halves adds the slow drift between two stretches of calm market,
      which a live window (minutes or hours after the reference) also has. The null
      reference is half as long as the live one, so the threshold errs on the safe side.
    """
    half = n_rows // 2
    if half < window or (n_ref is not None and half < n_ref):
        raise ValueError(f"reference too short: {n_rows} rows for window {window}")
    a, b = ((0, half), (half, n_rows)) if rng.random() < 0.5 else ((half, n_rows), (0, half))
    start = int(rng.integers(a[0], a[1] - window + 1))
    cur = np.arange(start, start + window)
    if n_ref is None:
        return np.arange(*b), cur
    off = int(rng.integers(b[0], b[1] - n_ref + 1))
    return np.arange(off, off + n_ref), cur


class _AlarmLatch:
    """Fires once when the statistic stays above threshold for ``persist`` checks in a row;
    re-arms only after the statistic drops back below."""

    def __init__(self, persist: int):
        self.persist, self.run = persist, 0

    def __call__(self, above: bool) -> bool:
        self.run = self.run + 1 if above else 0
        return self.run == self.persist


class KSMonitor:
    def __init__(
        self,
        ref: np.ndarray,
        window: int,
        alpha: float = 0.01,
        n_perm: int = 200,
        persist: int = 3,
        rng: np.random.Generator | None = None,
    ):
        rng = rng or np.random.default_rng(0)
        self.window = window
        self.ref_sorted = np.sort(ref, axis=0)
        null = np.empty(n_perm)
        for i in range(n_perm):
            r, c = _split_half_draw(len(ref), window, None, rng)
            null[i] = max_ks(np.sort(ref[r], axis=0), ref[c])[0]
        self.threshold = float(np.quantile(null, 1 - alpha))
        self.latch = _AlarmLatch(persist)

    @classmethod
    def from_threshold(cls, ref: np.ndarray, window: int, threshold: float, persist: int = 3) -> KSMonitor:
        """Rebuild a monitor whose threshold was computed earlier (e.g. a saved live model)."""
        self = cls.__new__(cls)
        self.window, self.ref_sorted, self.threshold = window, np.sort(ref, axis=0), float(threshold)
        self.latch = _AlarmLatch(persist)
        return self

    def check(self, cur: np.ndarray) -> tuple[float, int, bool]:
        stat, feat = max_ks(self.ref_sorted, cur)
        return stat, feat, self.latch(stat > self.threshold)


def domain_auc(A: np.ndarray, B: np.ndarray) -> float:
    """Cross-fitted AUC of a logistic classifier separating A (0) from B (1).

    Folds are the first and second halves *in time* of each sample, so the classifier
    never scores rows that sit right next to its training rows (autocorrelation)."""
    ha, hb = len(A) // 2, len(B) // 2
    folds = [(A[:ha], B[:hb], A[ha:], B[hb:]), (A[ha:], B[hb:], A[:ha], B[:hb])]
    z_all, s_all = [], []
    for a_tr, b_tr, a_te, b_te in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
        clf.fit(np.vstack([a_tr, b_tr]), np.r_[np.zeros(len(a_tr)), np.ones(len(b_tr))])
        s_all.append(clf.decision_function(np.vstack([a_te, b_te])))
        z_all.append(np.r_[np.zeros(len(a_te)), np.ones(len(b_te))])
    return float(roc_auc_score(np.concatenate(z_all), np.concatenate(s_all)))


class DomainAUCMonitor:
    def __init__(
        self,
        ref: np.ndarray,
        window: int,
        alpha: float = 0.01,
        n_perm: int = 100,
        persist: int = 2,
        rng: np.random.Generator | None = None,
    ):
        rng = rng or np.random.default_rng(1)
        n_ref = 2 * window  # reference sample = one contiguous chunk, twice the window
        start = int(rng.integers(0, len(ref) - n_ref + 1))
        self.ref_sample = ref[start : start + n_ref]
        null = np.empty(n_perm)
        for i in range(n_perm):
            r, c = _split_half_draw(len(ref), window, n_ref, rng)
            null[i] = domain_auc(ref[r], ref[c])
        self.threshold = float(np.quantile(null, 1 - alpha))
        self.latch = _AlarmLatch(persist)

    def check(self, cur: np.ndarray) -> tuple[float, bool]:
        auc = domain_auc(self.ref_sample, cur)
        return auc, self.latch(auc > self.threshold)


# ----------------------------------------------------------------------- performance (errors)


class CUSUM:
    """One-sided CUSUM: S = max(0, S + z - k), z = standardised score; alarm when S > H.
    Catches a sustained rise in nonconformity, i.e. the model got worse."""

    def __init__(self, mean: float, std: float, k: float, threshold: float):
        self.mean, self.std, self.k, self.threshold = mean, max(std, 1e-9), k, threshold
        self.S = 0.0

    def update(self, x: float) -> bool:
        self.S = max(0.0, self.S + (x - self.mean) / self.std - self.k)
        if self.S > self.threshold:
            self.S = 0.0
            return True
        return False

    @staticmethod
    def vector_step(mean: float, std: float, k: float) -> Callable:
        def step(state, x):
            S = np.maximum(0.0, state + (x - mean) / max(std, 1e-9) - k)
            return S, S

        return step


class PageHinkley:
    """Page-Hinkley test on 0/1 errors: alarm when cumulative excess error over the
    running mean (minus tolerance delta) rises more than lambda above its minimum."""

    def __init__(self, delta: float, threshold: float):
        self.delta, self.threshold = delta, threshold
        self.reset()

    def reset(self) -> None:
        self.n, self.mean, self.m, self.m_min = 0, 0.0, 0.0, 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.m += x - self.mean - self.delta
        self.m_min = min(self.m_min, self.m)
        if self.m - self.m_min > self.threshold:
            self.reset()
            return True
        return False

    @staticmethod
    def vector_step(delta: float) -> Callable:
        def step(state, x):
            n, mean, m, m_min = state
            n = n + 1
            mean = mean + (x - mean) / n
            m = m + x - mean - delta
            m_min = np.minimum(m_min, m)
            return (n, mean, m, m_min), m - m_min

        return step

    @staticmethod
    def vector_init(n_sims: int):
        z = np.zeros(n_sims)
        return (z, z.copy(), z.copy(), z.copy())


def mean_uncertainty(parts: list[np.ndarray], batch: int) -> float:
    """How far the live mean of a score may sit from the mean of the reference ``parts``.

    Two sources, added in quadrature:
    * sampling error: the standard error of the pooled mean, from means of batches of
      ``batch`` steps (long batches, so slow swings in the data are counted);
    * model mismatch: the parts are independent estimates of the same level (e.g.
      out-of-fold history and the calibration window); half their spread is how far
      two honest estimates disagree, which a live model can disagree by too.
    """
    pooled = np.concatenate(parts)
    n_batch = max(len(pooled) // batch, 4)
    means = pooled[: n_batch * (len(pooled) // n_batch)].reshape(n_batch, -1).mean(axis=1)
    se = means.std(ddof=1) / np.sqrt(n_batch)
    level = [float(p.mean()) for p in parts if len(p)]
    mismatch = (max(level) - min(level)) / 2 if len(level) > 1 else 0.0
    return float(np.hypot(se, mismatch))


def calibrate_arl0(
    step: Callable,
    init_state,
    ref_values: np.ndarray,
    target_arl: float,
    grid: np.ndarray,
    block: int,
    n_sims: int = 200,
    rng: np.random.Generator | None = None,
    mean_sd: float = 0.0,
    offset_groups: int = 20,
) -> tuple[float, np.ndarray]:
    """Smallest threshold in ``grid`` whose average run length to a false alarm is at
    least ``target_arl``, measured on stationary-bootstrap replays of ``ref_values``
    (mean block length ``block``, so autocorrelation survives the resampling).

    The detector's statistic path does not depend on the threshold, so one pass
    measures every grid value at once. Runs are censored at 3 x target, which makes
    the estimate conservative (it can only under-state ARL0).

    ``mean_sd``: the reference mean is itself an estimate, so the live stream's true mean
    differs from it. Runs are split into ``offset_groups`` groups; each group gets one
    random offset with this standard deviation (see ``mean_uncertainty``) and its own
    ARL0 (plain mean of its runs: within one stream, alarms per step = 1 / mean run length).
    Across groups we average *rates* (harmonic mean of ARL0), because a stream whose
    baseline is too low alarms often, and a too-high one cannot make up for it.
    Returns (threshold, estimated ARL0 per grid value).
    """
    rng = rng or np.random.default_rng(2)
    ref_values = np.asarray(ref_values, dtype=float)
    n, G = len(ref_values), len(grid)
    groups = offset_groups if mean_sd > 0 else 1
    if n_sims % groups:
        raise ValueError("n_sims must be a multiple of offset_groups")
    offset = np.repeat(rng.normal(0.0, mean_sd, groups) if mean_sd > 0 else np.zeros(1), n_sims // groups)
    max_len = int(3 * target_arl)
    first = np.full((n_sims, G), float(max_len))
    # A run crosses grid value g the first time its statistic exceeds it, so the first-crossing
    # times of every g follow from the running maximum alone: whenever the maximum rises from
    # m_old to m_new, the grid values in [m_old, m_new) are crossed at that step. (Checking every
    # grid value at every step gives the same answer, G times slower.)
    run_max = np.full(n_sims, -np.inf)
    top = grid[-1]
    idx = rng.integers(0, n, n_sims)
    state = init_state
    chunk = 4096
    for t0 in range(0, max_len, chunk):
        jumps = rng.random((chunk, n_sims)) < 1.0 / block
        fresh = rng.integers(0, n, (chunk, n_sims))
        for i in range(min(chunk, max_len - t0)):
            idx = np.where(jumps[i], fresh[i], (idx + 1) % n)
            state, stat = step(state, ref_values[idx] + offset)
            for r in np.flatnonzero(stat > run_max):
                lo = np.searchsorted(grid, run_max[r], side="left")
                hi = np.searchsorted(grid, stat[r], side="left")
                first[r, lo:hi] = t0 + i + 1
            run_max = np.maximum(run_max, stat)
        if (run_max > top).all():
            break
    arl = 1.0 / (1.0 / first.reshape(groups, -1, G).mean(axis=1)).mean(axis=0)
    ok = np.nonzero(arl >= target_arl)[0]
    return float(grid[ok[0]] if len(ok) else grid[-1]), arl
