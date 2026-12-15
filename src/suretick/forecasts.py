"""Bring your own model: a CSV of its forecasts and what happened, trust decisions out.

CSV format (one row per forecast, oldest first, evenly spaced in time):

    p_down,p_flat,p_up,y,move_ticks,half_spread_ticks

* ``p_down, p_flat, p_up``: the model's probabilities for the next ``horizon`` steps. They
  must come from a model that had not trained on these rows (out of sample).
* ``y``: what actually happened, as 0/1/2 or down/flat/up. The last few rows may be empty
  (their outcome is not known yet); nothing else may be.
* ``move_ticks`` and ``half_spread_ticks`` are optional. With them the report adds the
  market-maker value of each way of acting (see ``metrics.py``); without them it reports
  how often the actions were right.

The first share of the rows (25% by default) teaches the layer what healthy looks like;
every later row is decided with only the outcomes that had matured by then.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from .conformal import commit_decisions
from .metrics import side_value_steps
from .trust import PULL_ASK, TrustConfig, TrustLayer, replay

MIN_ROWS = 3000
MAX_ROWS = 2_000_000
MAX_BYTES = 150 * 2**20
CLASSES = {"down": 0, "flat": 1, "up": 2}


class ForecastError(ValueError):
    """The forecasts cannot be analysed; the message says why, in plain words."""


def read_forecasts(source: bytes | str | Path) -> tuple[np.ndarray, np.ndarray, tuple | None]:
    """Parse and check a forecasts CSV. Returns (probs, y, econ) with y = -1 where unknown
    (trailing rows only) and econ = (move, half_spread) or None."""
    if isinstance(source, bytes):
        if len(source) > MAX_BYTES:
            raise ForecastError(f"the file is larger than {MAX_BYTES // 2**20} MB")
        source = io.BytesIO(source)
    try:
        raw = pd.read_csv(source, nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as e:
        raise ForecastError(f"could not read the CSV ({e})") from None
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    need = ["p_down", "p_flat", "p_up", "y"]
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise ForecastError(f"missing columns: {', '.join(missing)} (need p_down, p_flat, p_up, y)")
    if len(raw) > MAX_ROWS:
        raise ForecastError(f"too many rows: the limit is {MAX_ROWS:,}")
    probs = raw[["p_down", "p_flat", "p_up"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(probs).all():
        raise ForecastError("some probabilities are empty or not numbers")
    if (probs < 0).any() or (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        raise ForecastError("each row's three probabilities must be between 0 and 1 and add up to 1")
    label = raw["y"]
    if not pd.api.types.is_numeric_dtype(label):
        label = (
            label.astype(str)
            .str.strip()
            .str.lower()
            .replace({"": np.nan, "nan": np.nan})
            .map(lambda v: CLASSES.get(v, v) if isinstance(v, str) else v)
        )
    y = pd.to_numeric(label, errors="coerce").to_numpy(float)
    known = np.isfinite(y)
    if known.sum() == 0:
        raise ForecastError("the y column has no outcomes")
    last = int(np.flatnonzero(known)[-1]) + 1
    if not known[:last].all():
        raise ForecastError("the y column has gaps; only the last rows may be empty")
    if ((y[:last] % 1) != 0).any() or (y[:last] < 0).any() or (y[:last] > 2).any():
        raise ForecastError("y must be 0, 1, 2 (or down, flat, up)")
    y = np.where(known, y, -1).astype(int)
    econ = None
    if {"move_ticks", "half_spread_ticks"} <= set(raw.columns):
        move = pd.to_numeric(raw["move_ticks"], errors="coerce").to_numpy(float)
        half = pd.to_numeric(raw["half_spread_ticks"], errors="coerce").to_numpy(float)
        for name, col in (("move_ticks", move), ("half_spread_ticks", half)):
            if not np.isfinite(col[:last]).all():
                raise ForecastError(f"the {name} column has blank or non-numeric values")
        econ = (np.nan_to_num(move), np.nan_to_num(half))
    if len(raw) < MIN_ROWS:
        raise ForecastError(f"too few rows: {len(raw):,} (need at least {MIN_ROWS:,})")
    return probs, y, econ


def _value(side: np.ndarray, econ: tuple | None, lo: int) -> float | None:
    if econ is None:
        return None
    return float(side_value_steps(side, econ[0][lo:], econ[1][lo:]).mean())


def _hit_rate(side: np.ndarray, y: np.ndarray) -> float | None:
    """Of the up/down actions with a known outcome, the share that were right."""
    act = (side != 0) & (y >= 0)
    if not act.any():
        return None
    return float((np.where(side[act] == 1, 2, 0) == y[act]).mean())


def analyze_forecasts(
    probs: np.ndarray,
    y: np.ndarray,
    econ: tuple | None = None,
    horizon: int = 10,
    calibration: float = 0.25,
    adapt: bool = True,
    seed: int = 0,
) -> dict:
    """Run the trust layer over a recorded stream of someone's forecasts."""
    n = len(y)
    if not 0.05 <= calibration <= 0.8:
        raise ForecastError("the calibration share must be between 0.05 and 0.8")
    if horizon < 1:
        raise ForecastError("the horizon must be at least 1 step")
    n_cal = int(n * calibration)
    known = int((y >= 0).sum())
    if n_cal < 1000 or n_cal > known:
        raise ForecastError("the calibration part needs at least 1,000 rows with known outcomes")
    if n - n_cal < 2000:
        raise ForecastError("fewer than 2,000 rows are left to decide on after calibration")
    layer = TrustLayer(TrustConfig(adapt=adapt, horizon=horizon, seed=seed)).calibrate(
        probs[:n_cal], y[:n_cal]
    )
    tr = replay(layer, probs, y, n_cal, n, horizon)
    pred = probs[n_cal:].argmax(1)
    argmax_side = np.where(pred == 2, 1, np.where(pred == 0, -1, 0))
    com = commit_decisions(probs, y, n_cal, n, horizon)[n_cal:]
    ways = {
        "every_forecast": argmax_side,
        "commit_rule": np.where(com, argmax_side, 0),
        "trust_layer": tr.side,
    }
    live = y[n_cal:]
    report = {
        "rows": n,
        "calibration_rows": n_cal,
        "decided_rows": n - n_cal,
        "healthy_share": float((tr.state == "healthy").mean()),
        "stand_down_share": float((tr.state == "stand_down").mean()),
        "remapped_share": float((tr.state == "adapted").mean()),
        "events": [
            {"row": n_cal + e["t"], **{k: v for k, v in e.items() if k not in ("t", "forecast")}}
            for e in tr.events
            if e["type"] != "recalibrated"
        ],
        "ways": {
            name: {
                "acts": float((side != 0).mean()),
                "hit_rate": _hit_rate(side, live),
                "value": _value(side, econ, n_cal),
            }
            for name, side in ways.items()
        },
        "has_value": econ is not None,
    }
    report["_trace"] = tr
    report["_start"] = n_cal
    return report


def decisions_csv(report: dict) -> str:
    """One line per decided row: what the layer said."""
    tr, start = report["_trace"], report["_start"]
    out = pd.DataFrame(
        {
            "row": np.arange(start, start + len(tr.action)),
            "action": tr.action,
            "state": tr.state,
            "side": np.where(tr.side == 1, PULL_ASK, np.where(tr.side == -1, "pull_bid", "")),
            "stress": tr.stress.round(3),
        }
    )
    return out.to_csv(index=False)


def sample_csv() -> str:
    """An example forecasts file (simulated market, a model trained once, then a harmful shift)."""
    from .data.synthetic import generate, make_scenario
    from .experiment import prepare
    from .models import make_model
    from .stream import StreamConfig

    cfg = StreamConfig()
    sc = make_scenario("concept_only")
    P = prepare(generate(sc, seed=7), cfg, n_train=5800, n_cal=1990, shifts=sc.shifts())
    model = make_model("lightgbm", seed=7).fit(P.X[P.train], P.y[P.train])
    lo, hi = P.cal.start, len(P.y) - cfg.h
    probs = model.predict_proba(P.X[lo:hi])
    df = pd.DataFrame(probs, columns=["p_down", "p_flat", "p_up"])
    df["y"] = P.y[lo:hi]
    df["move_ticks"] = P.move[lo:hi]
    df["half_spread_ticks"] = P.half_spread[lo:hi]
    return df.to_csv(index=False, float_format="%.5g")
