"""Train the models shipped with live mode from recorded Binance books.

    python scripts/build_live_models.py                       # latest unbroken stretch, every symbol
    python scripts/build_live_models.py --train-min 120 --symbols btcusdt

Each model trains on the newest unbroken stretch of the recording (four hours by default: on a
held-out afternoon of Bitcoin, 20 minutes of training gave 54.6% 3-way accuracy and a day gave
56.8%) and calibrates on the 5 minutes after it (plus a short feature warm-up), then is saved to
src/suretick/live_models/<symbol>.json.gz. Live mode starts from it and keeps adapting to the market
of the day (recalibration, retraining, regime memory). If the newest stretch is shorter than asked,
the model trains on what there is (at least 20 minutes) and says so.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from suretick.data.binance import load_book
from suretick.live import LEVELS, MODEL_DIR, build_live_model, save_live_model
from suretick.stream import StreamConfig

STEPS_PER_MIN = 600


def latest_clean_stretch(book: pd.DataFrame, rows: int, min_rows: int) -> tuple[int, int] | None:
    """The newest run of rows without feed gaps, cut to its last ``rows`` (None if under ``min_rows``)."""
    gap = book["gap"].to_numpy(dtype=bool)
    edges = np.r_[-1, np.flatnonzero(gap), len(book)]
    for i in range(len(edges) - 2, -1, -1):  # newest first
        lo, hi = edges[i] + 1, edges[i + 1]
        if hi - lo >= min_rows:
            return max(lo, hi - rows), hi
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--symbols", nargs="+", default=["btcusdt", "ethusdt", "solusdt"])
    ap.add_argument("--train-min", type=int, default=240, help="minutes to train on (default 240)")
    ap.add_argument("--lookback-h", type=int, default=36, help="how far back to look for an unbroken stretch")
    ap.add_argument("--end", default=None, help="UTC end of the search (default: 30 s ago)")
    ap.add_argument("--out", type=Path, default=MODEL_DIR)
    a = ap.parse_args()
    end = pd.Timestamp(a.end) if a.end else pd.Timestamp.now(tz="UTC").floor("s") - pd.Timedelta(seconds=30)
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    start = end - pd.Timedelta(hours=a.lookback_h)
    cfg = StreamConfig()
    for symbol in a.symbols:
        book = load_book(a.root, symbol, start, end, levels=LEVELS)
        warm = 200  # rows before the first complete feature row
        need = (a.train_min + 5) * STEPS_PER_MIN + warm + cfg.embargo + cfg.h
        floor = (20 + 5) * STEPS_PER_MIN + warm + cfg.embargo + cfg.h  # 20 minutes of training at least
        span = latest_clean_stretch(book, need, min_rows=floor)
        if span is None:
            print(f"{symbol}: skipped, no unbroken stretch of 25 minutes in the last {a.lookback_h} h")
            continue
        book = book.iloc[span[0] : span[1]].reset_index(drop=True)
        n_cal = 5 * STEPS_PER_MIN
        n_train = len(book) - n_cal - warm - cfg.embargo - cfg.h
        if len(book) < need:
            have, used = len(book) / STEPS_PER_MIN, n_train / STEPS_PER_MIN
            print(f"{symbol}: only {have:.0f} minutes unbroken, training on {used:.0f}")
        art = build_live_model(book, symbol, cfg, n_train=n_train, n_cal=n_cal)
        path = a.out / f"{symbol}.json.gz"
        save_live_model(art, path)
        print(
            f"{symbol}: theta {art['theta']:.3f} ticks, {art['trained_from']} .. {art['trained_to']}, "
            f"{path.stat().st_size / 1024:.0f} KB -> {path}"
        )


if __name__ == "__main__":
    main()
