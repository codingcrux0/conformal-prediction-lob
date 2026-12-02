"""Adaptive Conformal Inference (ACI) with weighted conformal calibration and abstention."""

from __future__ import annotations

import numpy as np


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    level: float,
) -> float:
    """Compute finite-sample weighted conformal quantile at target `level = 1 - alpha`."""
    if len(scores) == 0:
        return 1.0
    level = float(np.clip(level, 0.0, 1.0))
    order = np.argsort(scores)
    s_sorted = scores[order]
    w_sorted = np.asarray(weights, dtype=float)[order]
    # Add +inf mass weight=1.0 for finite-sample exchangeability
    total_w = float(np.sum(w_sorted)) + 1.0
    cum_w = np.cumsum(w_sorted) / total_w
    idx = int(np.searchsorted(cum_w, level, side="left"))
    if idx >= len(s_sorted):
        return 1.0
    return float(s_sorted[idx])


class AdaptiveConformalClassifier:
    """Online ACI wrapper producing prediction sets over {0: down, 1: flat, 2: up}."""

    def __init__(
        self,
        calib_scores: np.ndarray,
        target_alpha: float = 0.10,
        gamma: float = 0.05,
        min_calib_size: int = 80,
    ) -> None:
        self.target_alpha = target_alpha
        self.alpha_t = target_alpha
        self.gamma = gamma
        self.min_calib_size = min_calib_size
        self.calib_scores = np.asarray(calib_scores, dtype=float)
        self.calib_weights = np.ones(len(self.calib_scores), dtype=float)

    def reset_calibration(
        self,
        calib_scores: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> None:
        self.calib_scores = np.asarray(calib_scores, dtype=float)
        if weights is None:
            self.calib_weights = np.ones(len(self.calib_scores), dtype=float)
        else:
            self.calib_weights = np.asarray(weights, dtype=float)
        self.alpha_t = self.target_alpha

    def set_weights(self, weights: np.ndarray) -> None:
        if len(weights) == len(self.calib_scores):
            self.calib_weights = np.asarray(weights, dtype=float)

    def predict_set(self, probs: np.ndarray) -> tuple[int, ...]:
        """Return conformal prediction set; empty or >1 labels implies abstention."""
        if len(self.calib_scores) < self.min_calib_size:
            return tuple()  # Abstain until calibration buffer refills

        q_hat = weighted_conformal_quantile(
            self.calib_scores, self.calib_weights, 1.0 - self.alpha_t
        )
        # Include class c iff nonconformity (1 - p_c) <= q_hat
        included = [c for c in range(len(probs)) if (1.0 - float(probs[c])) <= q_hat]
        return tuple(included)

    def update_online(self, err_t: int) -> float:
        """Gibbs & Candès ACI update on matured label error err_t in {0, 1}."""
        self.alpha_t = float(
            np.clip(
                self.alpha_t + self.gamma * (self.target_alpha - float(err_t)),
                0.005,
                0.995,
            )
        )
        return self.alpha_t
