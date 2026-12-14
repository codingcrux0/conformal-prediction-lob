"""Evaluation metrics, computed from one ``StreamResult``.

Phases: ``pre`` is before the first true shift. Each shift gets a ``during`` phase (the
first ``during`` steps, when policies are still reacting) and an ``after`` phase.

Quote-pull value (``value``): a toy market-maker lens on forecast quality. A market maker
quotes both sides at the touch. If it expects the price to rise it should pull its ASK (a
fill there sells just before the rise); if it expects a fall it pulls its BID. Pulling a
side forgoes the half-spread it would earn on a fill but avoids the move against it, so
the value of one pull is ``move - half_spread`` (up forecast) or ``-move - half_spread``
(down forecast), in ticks per fill opportunity. We assume fills happen independently of
the forecast; real fills are adversely selected, so real value would be higher. This is a
measuring stick for forecasts, not a profit claim or a full market-making simulator.
"""

from __future__ import annotations

import numpy as np

from .conformal import commit_decisions
from .stream import StreamResult

UNNECESSARY_DROP = 0.02  # a refit is "unnecessary" if the old model lost < 2 accuracy points


def quote_value_steps(res: StreamResult, idx: np.ndarray, move: np.ndarray, half_spread: np.ndarray):
    """Quote-pull value per step (ticks), acting on singleton conformal sets, and acting on
    every argmax forecast (ignoring uncertainty). Steps with no action are 0."""
    sets = res.sets[idx]
    only = sets.sum(1) == 1
    up, down = only & sets[:, 2], only & sets[:, 0]
    v_sets = np.where(up, move[idx] - half_spread[idx], 0.0) + np.where(
        down, -move[idx] - half_spread[idx], 0.0
    )
    pred = res.pred[idx]
    v_all = np.where(pred == 2, move[idx] - half_spread[idx], 0.0) + np.where(
        pred == 0, -move[idx] - half_spread[idx], 0.0
    )
    return v_sets, v_all


def quote_value(res: StreamResult, idx: np.ndarray, move: np.ndarray, half_spread: np.ndarray):
    """Mean of ``quote_value_steps`` (sets, argmax)."""
    v_sets, v_all = quote_value_steps(res, idx, move, half_spread)
    return float(v_sets.mean()), float(v_all.mean())


def side_value_steps(side: np.ndarray, move: np.ndarray, half_spread: np.ndarray) -> np.ndarray:
    """Quote-pull value per step for explicit actions: ``side`` +1 pulls the ask (expects up),
    -1 pulls the bid (expects down), 0 does nothing. Same economics as ``quote_value_steps``;
    the trust layer's decisions are scored with it."""
    return np.where(side == 1, move - half_spread, 0.0) + np.where(side == -1, -move - half_spread, 0.0)


def commit_value_steps(res: StreamResult, commit: np.ndarray, idx, move, half_spread) -> np.ndarray:
    """Quote-pull value per step when acting on the commit layer's decisions."""
    pred, act = res.pred[idx], commit[idx]
    return np.where(act & (pred == 2), move[idx] - half_spread[idx], 0.0) + np.where(
        act & (pred == 0), -move[idx] - half_spread[idx], 0.0
    )


def _phase_stats(res: StreamResult, lo: int, hi: int, econ=None, commit=None) -> dict:
    idx = np.arange(lo, hi)
    y = res.y[idx]
    covered = res.sets[idx, y]
    size = res.sets[idx].sum(1)
    keep = ~res.abstain[idx]
    correct = res.pred[idx] == y
    value, extra = {}, {}
    if econ is not None:
        value["value"], value["value_argmax"] = quote_value(res, idx, *econ)
    if commit is not None:  # the commit layer (same rule for every policy)
        c = commit[idx]
        extra = {
            "commit_rate": float(c.mean()),
            "commit_accuracy": float(correct[c].mean()) if c.any() else float("nan"),
        }
        if econ is not None:
            extra["value_commit"] = float(commit_value_steps(res, commit, idx, *econ).mean())
    return {
        **value,
        **extra,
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
    econ: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """All per-run metrics in one flat-ish dict (easy to turn into a table).
    ``econ`` = (forward move in ticks, half spread in ticks) per row, for ``value``."""
    out: dict = {"policy": res.policy}
    commit = commit_decisions(res.probs, res.y, res.start, res.end, res.h)
    for name, lo, hi in phases(res, shifts, during):
        for k, v in _phase_stats(res, lo, hi, econ, commit).items():
            out[f"{name}.{k}"] = v
    whole = _phase_stats(res, res.start, res.end, econ, commit)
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
    out["head_switches"] = len(res.switches())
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
