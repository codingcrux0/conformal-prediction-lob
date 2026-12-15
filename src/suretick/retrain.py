"""Keep the shipped live models fresh without ever making one worse.

``scripts/keep_training.py`` trains a candidate on the newest unbroken recording and compares it with the
model now shipped on a slice of the recording neither has seen. The candidate replaces the shipped model only
if it is better by more than chance. The comparison uses the one score both models share whatever dead-band
each was trained with: whether the up-or-down call is right on the rows where the price really moved. Both
models are scored on the same rows, so the test is paired (it looks at the rows where they disagree).
"""

from __future__ import annotations

import numpy as np

MIN_MOVED = 2000  # moved rows needed before a difference means anything
Z = 1.64  # one-sided 5%: the candidate must be better than chance, not just ahead
MIN_GAIN = 0.002  # ... and by at least 0.2 points, so a swap is worth a release


def direction_hits(proba: np.ndarray, move_ticks: np.ndarray) -> np.ndarray:
    """For each row where the price really moved: was P(up) vs P(down) pointing the right way?"""
    moved = np.isfinite(move_ticks) & (move_ticks != 0)
    return (proba[moved, 2] > proba[moved, 0]) == (move_ticks[moved] > 0)


def candidate_wins(new_hits: np.ndarray, old_hits: np.ndarray, z: float = Z) -> bool:
    """True if the candidate is right more often than the shipped model, by more than chance allows
    and by at least ``MIN_GAIN``."""
    if len(new_hits) != len(old_hits) or len(new_hits) < MIN_MOVED:
        return False
    d = new_hits.astype(float) - old_hits.astype(float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return bool(d.mean() >= MIN_GAIN and se > 0 and d.mean() / se >= z)
