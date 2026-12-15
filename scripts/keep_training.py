"""Retrain the shipped live models from the newest recording, and replace one only if it gets better.

    python scripts/keep_training.py --once                    # every symbol, one pass
    python scripts/keep_training.py --every-min 120           # keep going, one pass every two hours
    python scripts/keep_training.py --once --out /tmp/models  # candidates go elsewhere

Each pass, per symbol: take the newest unbroken stretch of the recording (up to ``--train-min`` minutes),
hold back its last ``--gate-min`` minutes, train a candidate on the rest, and score the candidate and the
model now shipped on the held-back slice (up-or-down accuracy where the price moved). The candidate is
saved only when it is better by more than chance (a paired test, one-sided 5%); otherwise the shipped
model stays and the pass says why.
Needs the recorder running (scripts/collect_binance.py). A saved model reaches users with the next release.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from build_live_models import STEPS_PER_MIN, latest_clean_stretch

from suretick.data.binance import load_book
from suretick.features import build_features, forward_move_ticks
from suretick.live import LEVELS, MODEL_DIR, SavedModel, build_live_model, load_live_model, save_live_model
from suretick.retrain import candidate_wins, direction_hits
from suretick.stream import StreamConfig


def hits_on(art: dict, hold: pd.DataFrame, cfg: StreamConfig) -> np.ndarray:
    f = build_features(hold, cfg.h, art["tick"])
    move = forward_move_ticks(hold, cfg.h, art["tick"]).to_numpy()
    ok = np.isfinite(f.to_numpy()).all(axis=1) & np.isfinite(move)
    return direction_hits(SavedModel(art["model"]).predict_proba(f.to_numpy()[ok]), move[ok])


def one_pass(a: argparse.Namespace) -> None:
    cfg = StreamConfig()
    end = pd.Timestamp.now(tz="UTC").floor("s") - pd.Timedelta(seconds=30)
    for symbol in a.symbols:
        book = load_book(
            a.root, symbol, end - pd.Timedelta(hours=a.lookback_h), end, levels=LEVELS, max_gap_s=a.max_gap_s
        )
        warm, hold_n = 200, a.gate_min * STEPS_PER_MIN
        need = (a.train_min + 5 + a.gate_min) * STEPS_PER_MIN + warm + cfg.embargo + cfg.h
        floor = (30 + 5 + a.gate_min) * STEPS_PER_MIN + warm + cfg.embargo + cfg.h
        span = latest_clean_stretch(book, need, min_rows=floor)
        if span is None:
            print(f"{symbol}: skipped, no unbroken stretch of {30 + 5 + a.gate_min} minutes", flush=True)
            continue
        book = book.iloc[span[0] : span[1]].reset_index(drop=True)
        fit, hold = book.iloc[: -hold_n - cfg.embargo - cfg.h], book.iloc[-hold_n:].reset_index(drop=True)
        n_cal = 5 * STEPS_PER_MIN
        n_train = len(fit) - n_cal - warm - cfg.embargo - cfg.h
        cand = build_live_model(fit, symbol, cfg, n_train=n_train, n_cal=n_cal)
        shipped = load_live_model(symbol)
        new = hits_on(cand, hold, cfg)
        old = hits_on(shipped, hold, cfg) if shipped else new
        win = shipped is None or candidate_wins(new, old, min_gain=a.margin)
        print(
            f"{symbol}: trained on {n_train / STEPS_PER_MIN:.0f} min; held-out up-or-down where it moved: "
            f"candidate {new.mean():.1%} vs shipped {old.mean():.1%} ({len(new):,} moved rows) -> "
            f"{'REPLACED' if win else 'kept the shipped model'}",
            flush=True,
        )
        if win:
            save_live_model(cand, a.out / f"{symbol}.json.gz")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument(
        "--symbols", nargs="+", default=["btcusdt", "ethusdt", "solusdt", "bnbusdt", "xrpusdt", "dogeusdt"]
    )
    ap.add_argument("--train-min", type=int, default=240)
    ap.add_argument("--gate-min", type=int, default=30, help="newest minutes held back to compare the models")
    ap.add_argument("--lookback-h", type=int, default=36)
    ap.add_argument(
        "--margin", type=float, default=0.002, help="points the candidate must win by (0.002 = 0.2)"
    )
    ap.add_argument(
        "--max-gap-s",
        type=float,
        default=5.0,
        help="a silence longer than this splits the recording (quiet coins keep a still book for 2-4 s)",
    )
    ap.add_argument("--out", type=Path, default=MODEL_DIR)
    ap.add_argument("--once", action="store_true", help="one pass, then stop")
    ap.add_argument("--every-min", type=int, default=120)
    a = ap.parse_args()
    while True:
        one_pass(a)
        if a.once:
            return
        time.sleep(a.every_min * 60)


if __name__ == "__main__":
    main()
