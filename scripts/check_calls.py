"""How accurate are the live up/down calls, and how many of them are there? Held-out recorded books.

    python scripts/check_calls.py                       # newest clean data, last 4 h held out, 1 s horizon
    python scripts/check_calls.py --horizons 1 3 10     # also 100 ms and 300 ms ahead

A call is "up" when the model puts more probability on up than on down, otherwise "down", and it is made
only on the most confident share of snapshots. Three numbers per row:

* right: the call matched what the price did (a call that ends flat counts as a miss),
* right when it moved: the same, leaving the calls that ended flat out (a flat outcome is neither a gain
  nor a loss before costs, so this is kinder; quote it only with that sentence next to it),
* calls per hour: how often that rule would speak.

Trains on the unbroken stretches before a cut and tests after it, like ``check_accuracy.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from check_accuracy import STEPS_PER_MIN, stretches

from suretick.data.binance import load_book
from suretick.features import build_features, forward_move_ticks, infer_tick, to_class
from suretick.live import LEVELS, live_model
from suretick.realdata import recorded_range
from suretick.stream import StreamConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--symbol", default="btcusdt")
    ap.add_argument("--days", type=int, default=3, help="how far back to read")
    ap.add_argument("--test-h", type=float, default=4.0, help="hours of the newest clean data held out")
    ap.add_argument("--horizons", type=int, nargs="+", default=[10], help="steps ahead (1 step = 100 ms)")
    a = ap.parse_args()
    _, last = recorded_range(a.root, a.symbol)
    book = load_book(a.root, a.symbol, last - pd.Timedelta(days=a.days), last, levels=LEVELS)
    tick = infer_tick(book)
    segs = [book.iloc[lo:hi].reset_index(drop=True) for lo, hi in stretches(book, 20 * STEPS_PER_MIN)]
    cfg = StreamConfig()
    for h in a.horizons:
        parts = []
        for seg in segs:
            f, m = build_features(seg, h, tick), forward_move_ticks(seg, h, tick)
            ok = np.isfinite(f.to_numpy()).all(axis=1) & np.isfinite(m.to_numpy())
            parts.append((f.to_numpy()[ok], m.to_numpy()[ok]))
        rows = np.cumsum([len(p[0]) for p in parts])
        k = int(np.searchsorted(rows, rows[-1] - int(a.test_h * 3600 * 10)))
        train, test = parts[:k], parts[k:]
        if not train or not test:
            raise SystemExit("not enough unbroken recording to split into train and test")
        X, m = np.vstack([p[0] for p in train]), np.concatenate([p[1] for p in train])
        Xte, mte = np.vstack([p[0] for p in test]), np.concatenate([p[1] for p in test])
        y, yte = to_class(m, 0.0), to_class(mte, 0.0)  # flat = the mid price did not move
        P = live_model(cfg).fit(X, y).predict_proba(Xte)
        hours = len(yte) / STEPS_PER_MIN / 60
        conf, call = np.maximum(P[:, 0], P[:, 2]), np.where(P[:, 2] > P[:, 0], 2, 0)
        moved = (yte != 1).mean()
        print(f"\n{a.symbol}, {h * 100} ms ahead: test {hours:.1f} h; price moved in {moved:.1%} of rows")
        head = ("share of snapshots called", "right", "ended flat", "right when it moved", "calls/hour")
        print(f"{head[0]:>26} {head[1]:>7} {head[2]:>11} {head[3]:>20} {head[4]:>11}")
        for q in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01):
            sel = conf >= np.quantile(conf, 1 - q)
            hit, flat = call[sel] == yte[sel], yte[sel] == 1
            against = ~hit & ~flat
            moved_ok = hit.sum() / max(hit.sum() + against.sum(), 1)
            per_hour = sel.sum() / hours
            print(f"{q:>26.0%} {hit.mean():7.1%} {flat.mean():11.1%} {moved_ok:20.1%} {per_hour:11,.0f}")


if __name__ == "__main__":
    main()
