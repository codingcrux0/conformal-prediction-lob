"""Train the models shipped with live mode from recorded Binance books.

    python scripts/build_live_models.py                       # latest 27 minutes, every symbol
    python scripts/build_live_models.py --end 2026-12-04T04:20:00Z --symbols btcusdt

Each model trains on 20 minutes and calibrates on the next 5 (plus a short feature warm-up),
then is saved to src/suretick/live_models/<symbol>.json.gz. Live mode starts from it and keeps
adapting to the market of the day (recalibration, retraining, regime memory).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from suretick.data.binance import load_book
from suretick.live import LEVELS, MODEL_DIR, build_live_model, save_live_model
from suretick.stream import StreamConfig

STEPS_PER_MIN = 600


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--symbols", nargs="+", default=["btcusdt", "ethusdt", "solusdt"])
    ap.add_argument("--end", default=None, help="UTC end of the training data (default: 30 s ago)")
    ap.add_argument("--out", type=Path, default=MODEL_DIR)
    a = ap.parse_args()
    end = pd.Timestamp(a.end) if a.end else pd.Timestamp.now(tz="UTC").floor("s") - pd.Timedelta(seconds=30)
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    start = end - pd.Timedelta(minutes=27)
    cfg = StreamConfig()
    for symbol in a.symbols:
        book = load_book(a.root, symbol, start, end, levels=LEVELS)
        gaps = float(book["gap"].mean())
        if gaps > 0.01:
            print(f"{symbol}: skipped, feed gaps cover {gaps:.1%} of {start:%H:%M}-{end:%H:%M} UTC")
            continue
        art = build_live_model(book, symbol, cfg, n_train=20 * STEPS_PER_MIN, n_cal=5 * STEPS_PER_MIN)
        path = a.out / f"{symbol}.json.gz"
        save_live_model(art, path)
        print(
            f"{symbol}: theta {art['theta']:.3f} ticks, {art['trained_from']} .. {art['trained_to']}, "
            f"{path.stat().st_size / 1024:.0f} KB -> {path}"
        )


if __name__ == "__main__":
    main()
