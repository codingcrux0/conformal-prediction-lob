"""Analyse your own order book: read a CSV, run the four policies, return the app's JSON.

CSV format (one row per snapshot, evenly spaced in time, oldest first):

    ts,bid_px_1,bid_sz_1,ask_px_1,ask_sz_1,bid_px_2,bid_sz_2,ask_px_2,ask_sz_2,...

* ``bid_px_i, bid_sz_i, ask_px_i, ask_sz_i`` for levels i = 1..L (L >= 1, best level first).
* Optional time column: ``ts`` (seconds, milliseconds, microseconds or nanoseconds since 1970, or
  seconds from any start) or ``time`` (a date-time, or a number as for ``ts``). Rows are put in time
  order, and a repeated timestamp keeps its last row. It is used to work out the spacing between
  rows; without it, ``step_seconds`` is used.
* Comma, semicolon, tab or ``|`` separated; a ``.gz`` file works too.

The first 30% of rows train the model (at most 20,000), the next 10% calibrate it (at
most 6,000), and every policy is replayed over the rest (at most the first 50,000 rows are used, which
keeps an analysis to a few minutes). We do not know when your market
changed, so there are no shift markers; alarms and reactions show what each policy saw.
"""

from __future__ import annotations

import io
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

MIN_ROWS = 12_000
MAX_ROWS = 500_000
MAX_BYTES = 150 * 2**20
MAX_ANALYSED = 50_000  # rows replayed at most (about 4 ms a row, so about 3 minutes)
MAX_REPEATED = 0.2  # more repeated timestamps than this means a coarse clock, not duplicate rows
MAX_BAD_SHARE = 0.05  # rows with empty, crossed or zero-size levels we will drop before refusing
TIME_NAMES = ("ts", "time", "timestamp", "datetime", "date")


class BookError(ValueError):
    """The uploaded data cannot be analysed; the message says why, in plain words."""


def _raw_bytes(source: bytes | str | Path) -> bytes | Path | str:
    """The file's bytes, un-gzipped when needed (checked against the size limit while unpacking)."""
    if not isinstance(source, bytes):
        return source
    if source[:2] == b"\x1f\x8b":
        d = zlib.decompressobj(31)
        try:
            source = d.decompress(source, MAX_BYTES + 1)
        except zlib.error:
            raise BookError("the file looks gzip-compressed but cannot be unpacked") from None
    if len(source) > MAX_BYTES:
        raise BookError(f"the file is larger than {MAX_BYTES // 2**20} MB")
    return source


def _separator(source) -> str:
    head = source[:4096] if isinstance(source, bytes) else Path(source).read_bytes()[:4096]
    line = head.decode("utf-8", errors="ignore").lstrip("\ufeff").split("\n", 1)[0]
    counts = {sep: line.count(sep) for sep in (",", ";", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] else ","


def _seconds(col: pd.Series) -> np.ndarray:
    """A time column as seconds. Numbers since 1970 may be in s, ms, us or ns; small numbers are
    seconds from any start. Anything else is read as a date-time."""
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().mean() > 0.9:
        t = num.to_numpy(dtype=float)
        top = np.nanmedian(np.abs(t)) if np.isfinite(t).any() else 0.0
        for limit, unit in ((1e17, 1e9), (1e14, 1e6), (1e11, 1e3)):  # ns, us, ms since 1970
            if top >= limit:
                return t / unit
        return t
    s = pd.to_datetime(col, errors="coerce", utc=True)
    return ((s - s.min()).dt.total_seconds()).to_numpy(dtype=float)


def read_book_csv(source: bytes | str | Path) -> tuple[pd.DataFrame, float | None]:
    """Parse and check a CSV order book. Returns (book, seconds between rows or None).

    What was tidied on the way (rows dropped, put in order) is in ``book.attrs["notes"]``."""
    source = _raw_bytes(source)
    try:
        raw = pd.read_csv(
            io.BytesIO(source) if isinstance(source, bytes) else source,
            sep=_separator(source),
            nrows=MAX_ROWS + 1,
        )
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as e:
        raise BookError(f"could not read the CSV ({e})") from None
    raw.columns = [str(c).strip().lower().lstrip("\ufeff") for c in raw.columns]
    levels = 0
    while all(f"{side}_{k}_{levels + 1}" in raw.columns for side in ("bid", "ask") for k in ("px", "sz")):
        levels += 1
    if levels == 0:
        raise BookError("missing columns: need at least bid_px_1, bid_sz_1, ask_px_1, ask_sz_1")
    if len(raw) > MAX_ROWS:
        raise BookError(f"too many rows: the limit is {MAX_ROWS:,}")
    cols = [f"{side}_{k}_{i}" for i in range(1, levels + 1) for side in ("bid", "ask") for k in ("px", "sz")]
    notes: list[str] = []
    coarse = False
    book = raw[cols].apply(pd.to_numeric, errors="coerce")
    ok = book.notna().all(axis=1) & (book["ask_px_1"] > book["bid_px_1"])
    ok &= (book[[c for c in cols if "_sz_" in c]] > 0).all(axis=1)
    if ok.mean() < 1 - MAX_BAD_SHARE:
        raise BookError(
            f"{(~ok).sum():,} rows are empty, non-numeric, crossed (ask <= bid) or have zero size; "
            "clean them first"
        )
    if not ok.all():
        notes.append(f"{(~ok).sum():,} unusable rows (empty, crossed or zero size) were left out")
    raw, book = raw[ok.to_numpy()], book[ok.to_numpy()]
    tname = next((c for c in TIME_NAMES if c in raw.columns), None)
    t = _seconds(raw[tname]) if tname else None
    if t is not None:
        good = np.isfinite(t)
        if not good.all():
            raw, book, t = raw[good], book[good], t[good]
        order = np.argsort(t, kind="stable")
        if (order != np.arange(len(t))).any():
            notes.append("the rows were not in time order, so they were sorted")
            raw, book, t = raw.iloc[order], book.iloc[order], t[order]
        keep = np.r_[np.diff(t) > 0, True]  # a repeated timestamp keeps its last row
        if (~keep).mean() > MAX_REPEATED:  # a coarse clock (many rows per tick): keep every row
            notes.append("many rows share a timestamp (a coarse clock), so the spacing is the file's average")
            coarse = True
        elif not keep.all():
            notes.append(f"{int((~keep).sum()):,} rows repeated a timestamp and were left out")
            raw, book, t = raw[keep], book[keep], t[keep]
        d = np.diff(t)
        if not coarse and len(d) and (np.abs(d - np.median(d)) > 0.5 * np.median(d)).mean() > 0.01:
            notes.append(
                "the rows are not evenly spaced in time, which the model assumes, so treat the results "
                "as approximate"
            )
    book = book.reset_index(drop=True)
    if len(book) < MIN_ROWS:
        raise BookError(
            f"too few rows: {len(book):,} (need at least {MIN_ROWS:,}, e.g. 20 minutes at 100 ms)"
            + (f"; note: {'; '.join(notes)}" if notes else "")
        )
    book.attrs["notes"] = notes
    return book, _step_seconds(t, coarse)


def _step_seconds(t: np.ndarray | None, coarse: bool = False) -> float | None:
    """Seconds between rows: the usual gap, or the average one when the clock is coarse."""
    if t is None or not np.isfinite(t).any():
        return None
    t = t[np.isfinite(t)]
    if coarse:
        step = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else 0.0
    else:
        d = np.diff(t)
        d = d[d > 0]
        step = float(np.median(d)) if len(d) else 0.0
    return float(f"{step:.4g}")  # 0.0999999 from millisecond rounding is 0.1 if step > 0 else None


def analyze_book(book: pd.DataFrame, step_seconds: float = 0.1, title: str = "Your order book") -> dict:
    """Run the four policies on ``book`` and package the result for the app."""
    from .demo import payload_from_prepared
    from .experiment import prepare
    from .features import infer_tick
    from .stream import StreamConfig

    if not 0 < step_seconds <= 3600:
        raise BookError(
            f"the spacing between rows came out as {step_seconds:g} s; it must be between 0 and 3600 "
            "seconds. Type the real spacing into 'Seconds between rows'"
        )
    notes = list(book.attrs.get("notes", []))
    if len(book) > MAX_ANALYSED:
        notes.append(f"the file has {len(book):,} rows; the first {MAX_ANALYSED:,} were analysed")
        book = book.iloc[:MAX_ANALYSED].reset_index(drop=True)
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
    try:
        P = prepare(book, cfg, n_train, n_cal, step_seconds=step_seconds, theta_rule=rule)
    except ValueError as e:
        raise BookError(f"the analysis could not run on this data ({e})") from None
    if len(P.y) - cfg.h - P.start < cfg.refit_delay:
        raise BookError("not enough rows after training and calibration to replay the policies")
    if len(np.unique(P.y[P.train])) < 3:
        raise BookError("the price never moves both up and down in the training rows")
    horizon = cfg.h * step_seconds
    n_levels = int(book.columns.str.startswith("bid_px_").sum())
    story = (
        f"{n:,} snapshots, {n_levels} level{'s' if n_levels != 1 else ''}, "
        f"{step_seconds:g} s apart. Trained on the first {n_train:,} rows, calibrated on the next "
        f"{n_cal:,}, then replayed. Forecast: the mid price {horizon:g} s ahead "
        f"(dead-band {P.theta:.2f} ticks)."
    )
    if notes:
        story += " Note: " + "; ".join(notes) + "."
    try:
        return payload_from_prepared(P, title, story, {"scenario": "upload"})
    except ValueError as e:
        raise BookError(f"the analysis could not run on this data ({e})") from None


def analyze_csv(source: bytes | str | Path, step_seconds: float | None = None) -> dict:
    """Read and analyse a CSV. ``step_seconds`` overrides the spacing found in the file."""
    book, found = read_book_csv(source)
    return analyze_book(book, step_seconds or found or 0.1)


def sample_csv() -> str:
    """An example CSV (simulated: a harmless shift, then a harmful one) to try the upload."""
    from .data.synthetic import generate, make_scenario

    book = generate(make_scenario("both"), seed=7).drop(columns=["regime"])
    return book.to_csv(index=False, float_format="%.6g")
