"""Forecasters. Each one maps features to probabilities over (down, flat, up).

All share one interface, ``fit(X, y)`` then ``predict_proba(X) -> (n, 3)``, so the stream
engine, conformal layer and evaluation treat them the same way.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FLAT

N_CLASSES = 3


OMP_HINT = (
    "LightGBM could not load its OpenMP library. On macOS run `brew install libomp`; on Linux "
    "install libgomp1 (e.g. `sudo apt install libgomp1`). Then try again."
)


def load_lightgbm():
    """Import LightGBM only when a model is trained, so the app opens even without it."""
    try:
        import lightgbm
    except (ImportError, OSError) as e:  # OSError: libomp / libgomp missing
        raise RuntimeError(f"{OMP_HINT} ({e})") from None
    return lightgbm


def _full_proba(probs: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Expand probabilities to all 3 classes when training saw only some of them."""
    out = np.zeros((probs.shape[0], N_CLASSES))
    out[:, seen] = probs
    return out


class Majority:
    """Always predicts the training class frequencies."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Majority:
        counts = np.bincount(y, minlength=N_CLASSES).astype(float)
        self.freq_ = counts / counts.sum()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile(self.freq_, (len(X), 1))


class Persistence:
    """ "The next move repeats the last one": P(y | class of the past h-step return).

    The probabilities are the training-set frequencies of each outcome given the
    last move's class, so persistence is a proper (calibratable) probabilistic model.
    """

    def __init__(self, ret_col: int, theta: float):
        self.ret_col, self.theta = ret_col, theta

    def _past_class(self, X: np.ndarray) -> np.ndarray:
        r = X[:, self.ret_col]
        c = np.full(len(r), FLAT)
        c[r > self.theta] = 2
        c[r < -self.theta] = 0
        return c

    def fit(self, X: np.ndarray, y: np.ndarray) -> Persistence:
        past = self._past_class(X)
        table = np.ones((N_CLASSES, N_CLASSES))  # +1 smoothing
        np.add.at(table, (past, y), 1.0)
        self.table_ = table / table.sum(axis=1, keepdims=True)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.table_[self._past_class(X)]


class Logistic:
    """Multinomial logistic regression on standardised features."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Logistic:
        self.model_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        clf = self.model_[-1]
        return _full_proba(self.model_.predict_proba(X), clf.classes_)


class LightGBM:
    """Gradient-boosted trees: the main forecaster. Small and regularised on purpose."""

    def __init__(self, seed: int = 0, **overrides):
        self.params = dict(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        self.params.update(overrides)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LightGBM:
        # A quiet retraining window can lack a class; with a single class, trees cannot be
        # grown at all, so fall back to class frequencies instead of crashing a live refit.
        self.model_ = Majority() if len(np.unique(y)) < 2 else load_lightgbm().LGBMClassifier(**self.params)
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if isinstance(self.model_, Majority):
            return self.model_.predict_proba(X)
        return _full_proba(self.model_.predict_proba(X), self.model_.classes_)


def make_model(name: str, seed: int = 0, ret_col: int | None = None, theta: float | None = None):
    """Factory used by scripts and the stream engine."""
    if name == "lightgbm":
        return LightGBM(seed=seed)
    if name == "logistic":
        return Logistic()
    if name == "majority":
        return Majority()
    if name == "persistence":
        if ret_col is None or theta is None:
            raise ValueError("persistence needs ret_col and theta")
        return Persistence(ret_col, theta)
    raise ValueError(f"unknown model {name!r}")


def out_of_fold_proba(factory, X: np.ndarray, y: np.ndarray, k: int, embargo: int) -> np.ndarray:
    """Honest probabilities for every training row: split the rows into k contiguous time
    blocks; predict each block with a model fit on the other blocks, leaving ``embargo``
    rows out on both sides (purging, so overlapping labels cannot leak).

    Used to set performance-monitor thresholds on a long out-of-sample error history
    instead of a few minutes of calibration data."""
    n = len(y)
    out = np.empty((n, N_CLASSES))
    edges = np.linspace(0, n, k + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        keep = np.r_[np.arange(0, max(lo - embargo, 0)), np.arange(min(hi + embargo, n), n)]
        out[lo:hi] = factory().fit(X[keep], y[keep]).predict_proba(X[lo:hi])
    return out
