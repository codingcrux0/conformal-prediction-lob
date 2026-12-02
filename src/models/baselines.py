"""Simple baselines for LOB direction forecasting: majority-class, persistence, logistic."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MajorityClassBaseline:
    """Always predicts the most frequent class observed in the training window."""

    def __init__(self, n_classes: int = 3) -> None:
        self.n_classes = n_classes
        self.probs_ = np.full(n_classes, 1.0 / n_classes)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "MajorityClassBaseline":
        counts = np.bincount(np.asarray(y, dtype=int), minlength=self.n_classes).astype(float)
        self.probs_ = counts / max(counts.sum(), 1.0)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.probs_, (len(X), 1))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class PersistenceBaseline:
    """Predicts direction directly from the sign of recent 1-step mid-price return."""

    def __init__(self, flat_threshold: float = 1e-4) -> None:
        self.flat_threshold = flat_threshold

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "PersistenceBaseline":
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        ret = X["mid_ret_1"].to_numpy()
        probs = np.full((len(X), 3), 0.15)
        down_mask = ret < -self.flat_threshold
        up_mask = ret > self.flat_threshold
        flat_mask = ~(down_mask | up_mask)
        probs[down_mask, 0] = 0.70
        probs[flat_mask, 1] = 0.70
        probs[up_mask, 2] = 0.70
        return probs

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class LogisticBaseline:
    """Standardized multinomial logistic regression baseline."""

    def __init__(self, max_iter: int = 300) -> None:
        self.pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=max_iter, random_state=42),
        )
        self.classes_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "LogisticBaseline":
        self.pipe.fit(X.to_numpy(), np.asarray(y, dtype=int))
        self.classes_ = self.pipe.named_steps["logisticregression"].classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.pipe.predict_proba(X.to_numpy())
        out = np.full((len(X), 3), 1e-6)
        assert self.classes_ is not None
        for col_idx, cls_id in enumerate(self.classes_):
            out[:, int(cls_id)] = raw[:, col_idx]
        return out / out.sum(axis=1, keepdims=True)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
