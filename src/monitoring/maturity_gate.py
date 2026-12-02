"""Label-maturity gate preventing future supervision leakage.

A prediction issued at step t over horizon h cannot be graded until step t + h.
This buffer stores pending predictions and releases only matured records.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass
class PendingPrediction:
    step: int
    x_row: np.ndarray
    probs: np.ndarray
    pred_set: tuple[int, ...]


@dataclass
class MaturedRecord:
    step: int
    x_row: np.ndarray
    probs: np.ndarray
    pred_set: tuple[int, ...]
    y_true: int
    nonconformity: float
    err: int


class LabelMaturityGate:
    """Queues predictions at t and releases matured labels once current_step >= t + h."""

    def __init__(self, horizon_steps: int = 1) -> None:
        self.horizon_steps = horizon_steps
        self._queue: deque[PendingPrediction] = deque()

    def push(
        self,
        step: int,
        x_row: np.ndarray,
        probs: np.ndarray,
        pred_set: tuple[int, ...],
    ) -> None:
        self._queue.append(
            PendingPrediction(step=step, x_row=x_row, probs=probs, pred_set=pred_set)
        )

    def release_matured(self, current_step: int, y_lookup: np.ndarray) -> list[MaturedRecord]:
        matured: list[MaturedRecord] = []
        while self._queue and (current_step - self._queue[0].step) >= self.horizon_steps:
            item = self._queue.popleft()
            y_true = int(y_lookup[item.step])
            nonconformity = float(1.0 - item.probs[y_true])
            err = 0 if y_true in item.pred_set else 1
            matured.append(
                MaturedRecord(
                    step=item.step,
                    x_row=item.x_row,
                    probs=item.probs,
                    pred_set=item.pred_set,
                    y_true=y_true,
                    nonconformity=nonconformity,
                    err=err,
                )
            )
        return matured

    def reset(self) -> None:
        self._queue.clear()
