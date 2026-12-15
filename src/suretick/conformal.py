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

from collections import deque
from math import exp, log

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_LOGIT_CAP = log((1 - 1e-6) / 1e-6)  # DensityRatio clips probabilities to [1e-6, 1 - 1e-6]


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
        # The classifier is linear, so its odds for one row are exp(x @ coef + icpt): no sklearn call needed.
        self._coef = self.clf_[-1].coef_[0] / self.clf_[0].scale_
        self._icpt = float(self.clf_[-1].intercept_[0] - self._coef @ self.clf_[0].mean_)
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        p = np.clip(self.clf_.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1 - p) * self.prior_, self.lo, self.hi)


    def row(self, x: np.ndarray) -> float:
        """The weight of one feature row: the same number as ``self(x[None])[0]``, in a few microseconds."""
        z = min(max(float(x @ self._coef) + self._icpt, -_LOGIT_CAP), _LOGIT_CAP)
        return min(max(exp(z) * self.prior_, self.lo), self.hi)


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


class CommitControl:
    """When to act on the top guess: a second promise, about commits, next to the set's.

    The answer set promises coverage (90% of sets contain the truth), but a set of two or
    three answers is no use to a trader, and on live Bitcoin 79-92% of sets were. This layer
    commits to the top guess when its probability is at least ``lam``, where ``lam`` is the
    lowest threshold whose commits over the last ``window`` matured forecasts were right at
    least ``goal`` of the time (with at least ``min_n`` such commits). ``goal`` starts at
    ``target`` and moves like ACI on every matured commit: a wrong one raises it by
    ``gamma * target``, a right one lowers it by ``gamma * (1 - target)``, so the long-run
    accuracy of commits is pulled to ``target`` even when the window's choice was lucky.
    ``goal`` never drops below ``target``, and while nothing is committed it drifts back
    towards ``target`` over about one window (otherwise one bad spell could stop commits
    for good: there would be no right commits to lower it). It uses matured labels only.
    """

    def __init__(
        self,
        target: float = 0.65,
        window: int = 3000,
        min_n: int = 50,
        gamma: float = 0.005,
        stride: int = 10,
        max_extra: float = 0.2,
    ):
        self.target, self.min_n, self.gamma, self.stride = target, min_n, gamma, stride
        self.max_goal = min(target + max_extra, 0.99)
        self.p_hist: deque = deque(maxlen=window)  # top-guess probability of matured forecasts
        self.ok_hist: deque = deque(maxlen=window)  # was the top guess right
        self.goal, self.lam, self.since = target, np.inf, 0

    def update(self, p_top: float, correct: bool, committed: bool) -> None:
        """Feed one matured forecast: its top-guess probability, whether that guess was
        right, and whether we committed to it."""
        self.p_hist.append(p_top)
        self.ok_hist.append(correct)
        if committed:
            self.goal += self.gamma * (self.target - float(correct))
        else:  # no feedback while it holds back: drift back towards target (over ~one window)
            self.goal -= (self.goal - self.target) / self.p_hist.maxlen
        self.goal = min(max(self.goal, self.target), self.max_goal)
        self.since += 1
        if self.since >= self.stride:
            self.refresh()

    def refresh(self) -> None:
        self.since = 0
        p = np.asarray(self.p_hist, dtype=float)
        if len(p) < self.min_n:
            self.lam = np.inf
            return
        order = np.argsort(-p, kind="stable")
        hits = np.cumsum(np.asarray(self.ok_hist, dtype=float)[order])
        k = np.arange(1, len(p) + 1)
        ps = p[order]
        # Cut only between distinct probabilities: ``p_top >= lam`` takes a whole tie group, so a
        # lucky prefix of a group must not qualify it.
        group_end = np.r_[ps[1:] != ps[:-1], True]
        ok = (k >= self.min_n) & (hits >= self.goal * k) & group_end
        self.lam = float(ps[np.flatnonzero(ok)[-1]]) if ok.any() else np.inf

    def commits(self, p_top: float) -> bool:
        return bool(p_top >= self.lam)


def commit_decisions(probs: np.ndarray, y: np.ndarray, start: int, end: int, h: int, **kw) -> np.ndarray:
    """Replay ``CommitControl`` over rows [start, end): the decision at t uses only labels
    that matured by t (forecasts made at or before t - h). Rows outside are False."""
    ctl = CommitControl(**kw)
    commit = np.zeros(len(y), dtype=bool)
    p_top = np.nanmax(probs, axis=1, initial=0.0)
    correct = probs.argmax(axis=1) == y
    for t in range(start, end):
        tp = t - h
        if tp >= start:
            ctl.update(float(p_top[tp]), bool(correct[tp]), bool(commit[tp]))
        commit[t] = ctl.commits(float(p_top[t]))
    return commit
