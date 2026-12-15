"""Held-out accuracy of the live forecaster on recorded books, three ways.

    python scripts/check_accuracy.py                              # newest clean data, last 4 h held out
    python scripts/check_accuracy.py --symbol ethusdt --test-h 6

Trains on the unbroken stretches of recording before a cut and tests on the stretches after it
(features are built inside each stretch, so a feed gap never leaks into a window). Reported for
three amounts of training data, with the model live mode trains (``live_model``):

* 3-way accuracy: the top guess against down / flat / up (flat = the mid price did not move).
* Up vs down when the price moved: forced choice between up and down, on the rows where it moved.
* Most confident 20%: 3-way accuracy on the fifth of forecasts with the highest top probability.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from suretick.data.binance import load_book
from suretick.features import build_features, forward_move_ticks, infer_tick, theta_balanced, to_class
from suretick.live import LEVELS, live_model
from suretick.realdata import recorded_range
from suretick.stream import StreamConfig

STEPS_PER_MIN = 600


def stretches(book: pd.DataFrame, min_rows: int) -> list[tuple[int, int]]:
    gap = book["gap"].to_numpy(dtype=bool)
    edges = np.r_[-1, np.flatnonzero(gap), len(book)]
    return [(a + 1, b) for a, b in zip(edges[:-1], edges[1:], strict=True) if b - a - 1 >= min_rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--symbol", default="btcusdt")
    ap.add_argument("--days", type=int, default=3, help="how far back to read")
    ap.add_argument("--test-h", type=float, default=4.0, help="hours of the newest clean data held out")
    a = ap.parse_args()
    h = StreamConfig().h
    _, last = recorded_range(a.root, a.symbol)
    book = load_book(a.root, a.symbol, last - pd.Timedelta(days=a.days), last, levels=LEVELS)
    tick = infer_tick(book)
    parts = []
    for lo, hi in stretches(book, 20 * STEPS_PER_MIN):
        seg = book.iloc[lo:hi].reset_index(drop=True)
        feats, move = build_features(seg, h, tick), forward_move_ticks(seg, h, tick)
        ok = np.isfinite(feats.to_numpy()).all(axis=1) & np.isfinite(move.to_numpy())
        parts.append((feats.to_numpy()[ok], move.to_numpy()[ok]))
    rows = np.cumsum([len(p[0]) for p in parts])
    test_rows = int(a.test_h * 3600 * 10)
    k = int(np.searchsorted(rows, rows[-1] - test_rows))  # stretches from k on are the test set
    train, test = parts[:k], parts[k:]
    if not train or not test:
        raise SystemExit("not enough unbroken recording to split into train and test")
    Xte, mte = np.vstack([p[0] for p in test]), np.concatenate([p[1] for p in test])
    hours = lambda n: n / STEPS_PER_MIN / 60  # noqa: E731
    n_train = sum(len(p[0]) for p in train)
    print(f"{a.symbol}: test {hours(len(Xte)):.1f} h, train stretches {hours(n_train):.1f} h")
    print(f"{'training data':>14} {'3-way':>7} {'up vs down':>11} {'top 20%':>8}")
    for label, minutes in (("20 min", 20), ("2 h", 120), ("all", None)):
        if minutes is None:
            X, m = np.vstack([p[0] for p in train]), np.concatenate([p[1] for p in train])
        else:
            X, m = train[-1][0][-minutes * STEPS_PER_MIN :], train[-1][1][-minutes * STEPS_PER_MIN :]
        theta = theta_balanced(m)
        y, yte = to_class(m, theta), to_class(mte, theta)
        P = live_model(StreamConfig()).fit(X, y).predict_proba(Xte)
        pred, conf = P.argmax(1), P.max(1)
        top = conf >= np.quantile(conf, 0.8)
        moved = yte != 1
        updown = ((P[moved][:, 2] > P[moved][:, 0]) == (yte[moved] == 2)).mean()
        three, best = (pred == yte).mean(), (pred[top] == yte[top]).mean()
        print(f"{label:>14} {three:7.3f} {updown:11.3f} {best:8.3f}")
    share = np.round(np.bincount(yte, minlength=3) / len(yte), 3)
    print(f"share of each class in the test set (down, flat, up): {share}")


if __name__ == "__main__":
    main()
