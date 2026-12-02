"""Conformal prediction sets: split, weighted (covariate shift) and adaptive (ACI).

Score: s(x, y) = 1 - p_hat(y | x). A class y enters the prediction set when
s(x, y) <= q_hat, i.e. when p_hat(y | x) >= 1 - q_hat.

* Split conformal: q_hat is the ceil((n + 1)(1 - alpha))-th smallest calibration score.
  With exchangeable data the set contains the truth with probability >= 1 - alpha.
* Weighted conformal (Tibshirani, Barber, Candes & Ramdas 2019): under covariate shift,
  each calibration score gets weight w(x_i) = p_now(x_i) / p_cal(x_i) and the test point
  gets w(x). Same formula, weighted counts.
* ACI (Gibbs & Candes 2021): the alpha used for q_hat moves after each matured label,
  alpha_{t+1} = alpha_t + gamma * (alpha - err_t). Misses shrink alpha (bigger sets),
  hits grow it. Long-run miss rate -> alpha even if the data shift.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def lac_scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nonconformity of the true label: 1 - predicted probability of what happened."""
    return 1.0 - probs[np.arange(len(y)), y]


def prediction_sets(probs: np.ndarray, q_hat: float | np.ndarray) -> np.ndarray:
    """Boolean (n, 3) array: class c is in the set iff 1 - p_c <= q_hat."""
    q = np.asarray(q_hat, dtype=float)
    if q.ndim:
        q = q[:, None]
    return (1.0 - probs) <= q


class Calibrator:
    """Holds calibration scores (optionally weighted) and returns q_hat for any alpha."""

    def __init__(self, scores: np.ndarray, weights: np.ndarray | None = None):
        scores = np.asarray(scores, dtype=float)
        order = np.argsort(scores, kind="stable")
        self.sorted_scores = scores[order]
        w = np.ones(len(scores)) if weights is None else np.asarray(weights, dtype=float)[order]
        self.cum_w = np.cumsum(w)
        self.total_w = float(self.cum_w[-1]) if len(w) else 0.0
        self.ess = float(w.sum() ** 2 / np.sum(w**2)) if len(w) else 0.0

    def __len__(self) -> int:
        return len(self.sorted_scores)

    def q_hat(self, alpha: float, w_test: float = 1.0) -> float:
        """Smallest score s with weighted share >= 1 - alpha, with the test point's
        weight placed at +infinity. Returns +inf (full set) or -inf (empty set) at the
        edges, which is what keeps ACI's guarantee valid."""
        if alpha <= 0.0 or len(self) == 0:
            return np.inf
        if alpha >= 1.0:
            return -np.inf
        target = (1.0 - alpha) * (self.total_w + w_test)
        j = int(np.searchsorted(self.cum_w, target - 1e-9, side="left"))
        return np.inf if j >= len(self) else float(self.sorted_scores[j])


class DensityRatio:
    """w(x) = p_now(x) / p_cal(x), estimated with a domain classifier (logistic regression).

    The classifier learns to tell calibration rows (label 0) from recent rows (label 1);
    its odds, corrected for the two sample sizes, estimate the density ratio. Weights are
    clipped to [lo, hi] so one odd row cannot dominate.
    """

    def __init__(self, lo: float = 0.05, hi: float = 20.0):
        self.lo, self.hi = lo, hi

    def fit(self, X_cal: np.ndarray, X_now: np.ndarray) -> DensityRatio:
        X = np.vstack([X_cal, X_now])
        z = np.r_[np.zeros(len(X_cal)), np.ones(len(X_now))]
        self.clf_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        self.clf_.fit(X, z)
        self.prior_ = len(X_cal) / len(X_now)
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        p = np.clip(self.clf_.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1 - p) * self.prior_, self.lo, self.hi)


class ACI:
    """Adaptive conformal inference: one running alpha_t, updated on matured labels."""

    def __init__(self, alpha: float = 0.1, gamma: float = 0.005):
        self.alpha, self.gamma = alpha, gamma
        self.alpha_t = alpha

    def update(self, miss: bool) -> float:
        self.alpha_t += self.gamma * (self.alpha - float(miss))
        return self.alpha_t

    def reset(self) -> None:
        self.alpha_t = self.alpha
