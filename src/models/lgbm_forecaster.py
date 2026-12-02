"""LightGBM mid-price direction forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb


class LightGBMForecaster:
    """Fast multi-class LightGBM forecaster over {0: down, 1: flat, 2: up}."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.model: lgb.LGBMClassifier | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "LightGBMForecaster":
        y_arr = np.asarray(y, dtype=int)
        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=120,
            learning_rate=0.06,
            num_leaves=23,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=self.random_state,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(X, y_arr)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.classes_ is None:
            raise RuntimeError("LightGBMForecaster must be fit before calling predict_proba.")
        raw = self.model.predict_proba(X)
        if len(self.classes_) == 3 and np.array_equal(self.classes_, np.array([0, 1, 2])):
            return raw
        out = np.full((len(X), 3), 1e-6)
        for col_idx, cls_id in enumerate(self.classes_):
            out[:, int(cls_id)] = raw[:, col_idx]
        return out / out.sum(axis=1, keepdims=True)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
