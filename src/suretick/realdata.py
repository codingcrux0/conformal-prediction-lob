"""Event windows on recorded Binance books, cut by the rules in ``configs/events.yaml``.

Shared by ``scripts/run_real.py`` (the event study) and ``scripts/build_real_demo.py``
(the app's Real market page), so both always use the same, pre-registered windows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data.binance import load_book
from .experiment import Prepared, prepare
from .screen import find_shocks
from .stream import StreamConfig

STEPS_PER_MIN = 600  # 100 ms grid


def utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def recorded_range(root: Path, symbol: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    hours = sorted({p.name[:11] for p in Path(root).glob(f"*/{symbol}/*.jsonl.gz")})
    if not hours:
        raise FileNotFoundError(f"no recordings for {symbol} under {root}")
    first = pd.to_datetime(hours[0], format="%Y%m%d_%H", utc=True)
    last = pd.to_datetime(hours[-1], format="%Y%m%d_%H", utc=True) + pd.Timedelta(hours=1)
    return first, last


def window_bounds(center: pd.Timestamp, rules: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    w = rules["window"]
    before = w["train_min"] + w["cal_min"] + w["pre_live_min"]
    return center - pd.Timedelta(minutes=before), center + pd.Timedelta(minutes=w["post_min"])


def prepare_window(
    root: Path, symbol: str, center: pd.Timestamp, rules: dict, cfg: StreamConfig, label: str | None
) -> Prepared | str:
    """Features and labels for one window, or the reason it must be skipped.

    ``label``: name of the event at ``center`` (drawn as a shift marker), or None for a
    calm window."""
    w = rules["window"]
    start, end = window_bounds(center, rules)
    try:
        book = load_book(root, symbol, start, end)
    except FileNotFoundError as e:
        return str(e)
    if book["gap"].mean() > w["max_gap_share"]:
        return f"feed gaps cover {book['gap'].mean():.1%} of the window"
    n_train = w["train_min"] * STEPS_PER_MIN - 200  # leave room for feature warm-up
    n_cal = w["cal_min"] * STEPS_PER_MIN - cfg.embargo - cfg.h
    # Compare timestamps, not integers: pandas 3 stores times in microseconds, while
    # Timestamp.value is nanoseconds (that mismatch once put every event past the window).
    at = int(book["time"].searchsorted(center))
    shifts = [(at, label)] if label else []
    return prepare(book, cfg, n_train, n_cal, shifts=shifts, step_seconds=0.1, theta_rule=rules["theta_rule"])


def event_windows(
    root: Path, rules: dict, calm: int = 0, shocks: bool = True, center: str | None = None
) -> list[tuple[pd.Timestamp, str, str]]:
    """The pre-registered windows as (center, kind, name): scheduled events inside the
    recorded range, screened shocks, and ``calm`` calm windows for false alarms. ``center``
    asks for one custom window instead."""
    if center:
        return [(utc(center), "event", "custom")]
    symbol = rules["symbol"]
    first, last = recorded_range(root, symbol)
    scheduled = [(utc(e["time"]), "scheduled", e["name"]) for e in rules["scheduled"]]
    windows = [w for w in scheduled if first <= w[0] <= last]
    if shocks:
        s = rules["shock_screen"]
        book = load_book(root, symbol, first, last, levels=1)
        found = find_shocks(
            book, s["vol_ratio"], s["lookback_h"], s["min_separation_h"], exclude=[w[0] for w in scheduled]
        )
        windows += [(t, "shock", f"shock {t:%m-%d %H:%M}") for t in found]
    if calm:
        busy = [w[0] for w in windows]
        rng = np.random.default_rng(0)
        candidates = pd.date_range(first + pd.Timedelta(hours=2), last - pd.Timedelta(hours=1), freq="30min")
        candidates = [c for c in candidates if all(abs(c - b) > pd.Timedelta(hours=3) for b in busy)]
        for c in rng.permutation(len(candidates))[:calm]:
            windows.append((candidates[c], "calm", f"calm {candidates[c]:%m-%d %H:%M}"))
    return windows
