"""Evaluation metrics from the abstract (section 7), computed from one ``StreamResult``.

Phases: ``pre`` is before the first true shift. Each shift gets a ``during`` phase (the
first ``during`` steps, when policies are still reacting) and an ``after`` phase.
"""

from __future__ import annotations

import numpy as np

from .stream import StreamResult

UNNECESSARY_DROP = 0.02  # a refit is "unnecessary" if the old model lost < 2 accuracy points


def _phase_stats(res: StreamResult, lo: int, hi: int) -> dict:
    idx = np.arange(lo, hi)
    y = res.y[idx]
    covered = res.sets[idx, y]
    size = res.sets[idx].sum(1)
    keep = ~res.abstain[idx]
    correct = res.pred[idx] == y
    return {
        "n": len(idx),
        "coverage": float(covered.mean()),
        "set_size": float(size.mean()),
        "abstention": float(1 - keep.mean()),
        "accuracy": float(correct.mean()),
        "nonabstained_accuracy": float(correct[keep].mean()) if keep.any() else float("nan"),
    }


def phases(res: StreamResult, shifts: list[tuple[int, str]], during: int) -> list[tuple[str, int, int]]:
    cuts = [s for s, _ in shifts if res.start < s < res.end]
    names = [n for s, n in shifts if res.start < s < res.end]
    out = [("pre", res.start, cuts[0] if cuts else res.end)]
    for i, (s, name) in enumerate(zip(cuts, names)):
        nxt = cuts[i + 1] if i + 1 < len(cuts) else res.end
        mid = min(s + during, nxt)
        out.append((f"{name}_during", s, mid))
        if mid < nxt:
            out.append((f"{name}_after", mid, nxt))
    return out


def summarize(
    res: StreamResult,
    shifts: list[tuple[int, str]],
    step_seconds: float,
    during: int = 3000,
    alpha: float = 0.1,
) -> dict:
    """All per-run metrics in one flat-ish dict (easy to turn into a table)."""
    out: dict = {"policy": res.policy}
    for name, lo, hi in phases(res, shifts, during):
        for k, v in _phase_stats(res, lo, hi).items():
            out[f"{name}.{k}"] = v
    whole = _phase_stats(res, res.start, res.end)
    out.update({f"all.{k}": v for k, v in whole.items()})
    out["all.coverage_gap"] = whole["coverage"] - (1 - alpha)

    # Detection per true shift and monitor: detected (1/0, so 1 - mean = miss rate) and the
    # delay to the first alarm before the next shift (only defined when detected).
    cuts = [s for s, _ in shifts if res.start < s < res.end]
    kinds = res.monitors
    for i, (s, name) in enumerate((s, n) for s, n in shifts if res.start < s < res.end):
        nxt = cuts[i + 1] if i + 1 < len(cuts) else res.end
        for kind in kinds:
            hits = [t for t in res.alarms(kind) if s <= t < nxt]
            out[f"detected.{name}.{kind}"] = float(bool(hits))
            out[f"delay_s.{name}.{kind}"] = (hits[0] - s) * step_seconds if hits else float("nan")

    # False alarms: alarms in the calm stretch before the first shift.
    calm_end = cuts[0] if cuts else res.end
    calm_hours = (calm_end - res.start) * step_seconds / 3600
    for kind in kinds:
        n_false = sum(1 for t in res.alarms(kind) if t < calm_end)
        out[f"false_alarms_per_h.{kind}"] = n_false / calm_hours

    refits = res.refits()
    hours = (res.end - res.start) * step_seconds / 3600
    out["refits"] = len(refits)  # refit attempts (each one trains a model)
    out["model_swaps"] = sum(1 for r in refits if r.get("kept", "new") == "new")
    out["refits_per_day"] = len(refits) / hours * 24
    out["unnecessary_refits"] = sum(
        1 for r in refits if r["old_acc_ref"] - r["old_acc_after_trigger"] < UNNECESSARY_DROP
    )
    return out


def bootstrap_ci(
    values, n_boot: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval, resampling whole events/seeds."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(v.mean()), float(lo), float(hi)


def rolling(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling mean (NaN until the window fills); used for plots."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[window - 1 :] = (c[window:] - c[:-window]) / window
    return out
