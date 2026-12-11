"""Analyse your own order book: read a CSV, run the four policies, return the app's JSON.

CSV format (one row per snapshot, evenly spaced in time, oldest first):

    ts,bid_px_1,bid_sz_1,ask_px_1,ask_sz_1,bid_px_2,bid_sz_2,ask_px_2,ask_sz_2,...

* ``bid_px_i, bid_sz_i, ask_px_i, ask_sz_i`` for levels i = 1..L (L >= 1, best level first).
* Optional time column: ``ts`` (seconds, any origin) or ``time`` (a date-time). It is
  only used to work out the spacing between rows; otherwise ``step_seconds`` is used.

The first 30% of rows train the model (at most 20,000), the next 10% calibrate it (at
most 6,000), and every policy is replayed over the rest. We do not know when your market
changed, so there are no shift markers; alarms and reactions show what each policy saw.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

MIN_ROWS = 12_000
MAX_ROWS = 500_000
MAX_BYTES = 150 * 2**20


class BookError(ValueError):
    """The uploaded data cannot be analysed; the message says why, in plain words."""


def read_book_csv(source: bytes | str | Path) -> tuple[pd.DataFrame, float | None]:
    """Parse and check a CSV order book. Returns (book, seconds between rows or None)."""
    if isinstance(source, bytes):
        if len(source) > MAX_BYTES:
            raise BookError(f"the file is larger than {MAX_BYTES // 2**20} MB")
        source = io.BytesIO(source)
    try:
        raw = pd.read_csv(source, nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as e:
        raise BookError(f"could not read the CSV ({e})") from None
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    levels = 0
    while all(f"{side}_{k}_{levels + 1}" in raw.columns for side in ("bid", "ask") for k in ("px", "sz")):
        levels += 1
    if levels == 0:
        raise BookError("missing columns: need at least bid_px_1, bid_sz_1, ask_px_1, ask_sz_1")
    if len(raw) > MAX_ROWS:
        raise BookError(f"too many rows: the limit is {MAX_ROWS:,}")
    cols = [f"{side}_{k}_{i}" for i in range(1, levels + 1) for side in ("bid", "ask") for k in ("px", "sz")]
    book = raw[cols].apply(pd.to_numeric, errors="coerce")
    ok = book.notna().all(axis=1) & (book["ask_px_1"] > book["bid_px_1"])
    ok &= (book[[c for c in cols if "_sz_" in c]] > 0).all(axis=1)
    if ok.mean() < 0.99:
        raise BookError(
            f"{(~ok).sum():,} rows are empty, non-numeric, crossed (ask <= bid) or have zero size; "
            "clean them first"
        )
    keep = ok.to_numpy()
    book = book[keep].reset_index(drop=True)
    if len(book) < MIN_ROWS:
        raise BookError(
            f"too few rows: {len(book):,} (need at least {MIN_ROWS:,}, e.g. 20 minutes at 100 ms)"
        )
    return book, _step_seconds(raw[keep])


def _step_seconds(raw: pd.DataFrame) -> float | None:
    if "ts" in raw.columns:
        t = pd.to_numeric(raw["ts"], errors="coerce").to_numpy(dtype=float)
    elif "time" in raw.columns:
        s = pd.to_datetime(raw["time"], errors="coerce", utc=True)
        t = (s - s.min()).dt.total_seconds().to_numpy(dtype=float)  # unit-safe (pandas 2 and 3)
    else:
        return None
    d = np.diff(t[np.isfinite(t)])
    d = d[d > 0]
    return float(np.median(d)) if len(d) else None


def analyze_book(book: pd.DataFrame, step_seconds: float = 0.1, title: str = "Your order book") -> dict:
    """Run the four policies on ``book`` and package the result for the app."""
    from .demo import payload_from_prepared
    from .experiment import prepare
    from .features import infer_tick
    from .stream import StreamConfig

    if not 0 < step_seconds <= 3600:
        raise BookError("the spacing between rows must be between 0 and 3600 seconds")
    cfg = StreamConfig()
    n = len(book)
    n_train = int(np.clip(0.3 * n, 3000, 20_000))
    n_cal = int(np.clip(0.1 * n, 1000, 6_000))
    try:
        tick = infer_tick(book)
    except ValueError as e:
        raise BookError(str(e)) from None
    spread = (book["ask_px_1"] - book["bid_px_1"]).iloc[:n_train] / tick
    # A book whose spread is almost always one tick (e.g. BTCUSDT) needs balanced classes;
    # half a spread would make nearly every move "up" or "down".
    rule = "balanced" if float(np.median(spread)) <= 1.5 else "spread"
    P = prepare(book, cfg, n_train, n_cal, step_seconds=step_seconds, theta_rule=rule)
    if len(P.y) - cfg.h - P.start < cfg.refit_delay:
        raise BookError("not enough rows after training and calibration to replay the policies")
    if len(np.unique(P.y[P.train])) < 3:
        raise BookError("the price never moves both up and down in the training rows")
    horizon = cfg.h * step_seconds
    story = (
        f"{n:,} snapshots, {book.columns.str.startswith('bid_px_').sum()} levels, "
        f"{step_seconds:g} s apart. Trained on the first {n_train:,} rows, calibrated on the next "
        f"{n_cal:,}, then replayed. Forecast: the mid price {horizon:g} s ahead "
        f"(dead-band {P.theta:.2f} ticks)."
    )
    return payload_from_prepared(P, title, story, {"scenario": "upload"})


def analyze_csv(source: bytes | str | Path, step_seconds: float | None = None) -> dict:
    """Read and analyse a CSV. ``step_seconds`` overrides the spacing found in the file."""
    book, found = read_book_csv(source)
    return analyze_book(book, step_seconds or found or 0.1)


def sample_csv() -> str:
    """An example CSV (simulated: a harmless shift, then a harmful one) to try the upload."""
    from .data.synthetic import generate, make_scenario

    book = generate(make_scenario("both"), seed=7).drop(columns=["regime"])
    return book.to_csv(index=False, float_format="%.6g")
