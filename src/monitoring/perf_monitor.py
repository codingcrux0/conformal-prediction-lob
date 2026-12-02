"""Performance monitor: one-sided CUSUM on conformal nonconformity scores."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PerfMonitorResult:
    alarm: bool
    cusum_stat: float
    threshold: float


class CUSUMPerformanceMonitor:
    """Detects upward shifts in standardized nonconformity scores (harmful shift)."""

    def __init__(
        self,
        baseline_scores: np.ndarray,
        k: float = 0.25,
        h: float = 5.0,
    ) -> None:
        self.k = k
        self.h = h
        self.mean = 0.0
        self.std = 1.0
        self.stat = 0.0
        self.reset_baseline(baseline_scores)

    def reset_baseline(self, baseline_scores: np.ndarray) -> None:
        scores = np.asarray(baseline_scores, dtype=float)
        self.mean = float(np.mean(scores)) if len(scores) else 0.5
        self.std = max(float(np.std(scores)) if len(scores) else 0.2, 1e-3)
        self.stat = 0.0

    def update(self, nonconformity_score: float) -> PerfMonitorResult:
        z = (nonconformity_score - self.mean) / self.std
        self.stat = max(0.0, self.stat + z - self.k)
        alarm = self.stat >= self.h
        return PerfMonitorResult(alarm=alarm, cusum_stat=self.stat, threshold=self.h)
