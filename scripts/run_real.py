"""Real tier: event study on recorded Binance books around each event in configs/events.yaml.

    python scripts/run_real.py                      # scheduled events + screened shocks
    python scripts/run_real.py --calm 6             # also 6 calm windows (false alarms)
    python scripts/run_real.py --center 2026-12-02T20:00:00Z   # one custom window (testing)

For every window: train on the first hour, calibrate on the next 20 min, then replay every
policy through the event. Writes results/real/{runs.csv, summary.md, windows.csv}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from suretick.data.binance import load_book
from suretick.experiment import run_all_policies
from suretick.metrics import summarize
from suretick.realdata import STEPS_PER_MIN, prepare_window, recorded_range, utc
from suretick.report import markdown_tables, summarize_runs
from suretick.screen import find_shocks
from suretick.stream import StreamConfig


def run_window(root, symbol, center, kind, name, rules, cfg) -> list[dict] | str:
    P = prepare_window(root, symbol, center, rules, cfg, None if kind == "calm" else "event")
    if isinstance(P, str):
        return P
    rows = []
    for r in run_all_policies(P, cfg).values():
        m = summarize(r, P.shifts, P.step_seconds, during=5 * STEPS_PER_MIN, alpha=cfg.alpha, econ=P.econ)
        rows.append({"scenario": kind, "seed": name, **m})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--rules", type=Path, default=Path("configs/events.yaml"))
    ap.add_argument("--calm", type=int, default=0, help="number of calm windows to add")
    ap.add_argument("--no-shocks", action="store_true")
    ap.add_argument("--center", default=None, help="run one window centred here (UTC)")
    ap.add_argument("--out", type=Path, default=Path("results/real"))
    a = ap.parse_args()
    rules = yaml.safe_load(a.rules.read_text())
    symbol = rules["symbol"]
    cfg = StreamConfig(h=rules["horizon_steps"])
    first, last = recorded_range(a.root, symbol)
    print(f"recordings for {symbol}: {first} .. {last}")

    windows = []  # (center, kind, name)
    if a.center:
        windows.append((utc(a.center), "event", "custom"))
    else:
        scheduled = [(utc(e["time"]), "scheduled", e["name"]) for e in rules["scheduled"]]
        windows += [w for w in scheduled if first <= w[0] <= last]
        if not a.no_shocks:
            s = rules["shock_screen"]
            book = load_book(a.root, symbol, first, last, levels=1)
            shocks = find_shocks(
                book,
                s["vol_ratio"],
                s["lookback_h"],
                s["min_separation_h"],
                exclude=[w[0] for w in scheduled],
            )
            windows += [(t, "shock", f"shock {t:%m-%d %H:%M}") for t in shocks]
        if a.calm:
            busy = [w[0] for w in windows]
            rng = np.random.default_rng(0)
            candidates = pd.date_range(
                first + pd.Timedelta(hours=2), last - pd.Timedelta(hours=1), freq="30min"
            )
            candidates = [c for c in candidates if all(abs(c - b) > pd.Timedelta(hours=3) for b in busy)]
            for c in rng.permutation(len(candidates))[: a.calm]:
                windows.append((candidates[c], "calm", f"calm {candidates[c]:%m-%d %H:%M}"))

    a.out.mkdir(parents=True, exist_ok=True)
    rows, log = [], []
    for center, kind, name in windows:
        res = run_window(a.root, symbol, center, kind, name, rules, cfg)
        status = "ok" if isinstance(res, list) else f"skipped: {res}"
        print(f"{name:28s} {center}  {status}", flush=True)
        log.append({"name": name, "kind": kind, "center": center, "status": status})
        if isinstance(res, list):
            rows += res
    pd.DataFrame(log).to_csv(a.out / "windows.csv", index=False)
    if not rows:
        raise SystemExit("no window could be evaluated yet (record more data)")
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "runs.csv", index=False)
    summary = summarize_runs(df)
    summary.to_csv(a.out / "summary.csv", index=False)
    kinds = list(dict.fromkeys(df["scenario"]))
    (a.out / "summary.md").write_text(
        f"# Real tier: {symbol} (mean [95% bootstrap CI over windows])\n" + markdown_tables(summary, kinds)
    )
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
