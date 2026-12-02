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

from lobcp.data.binance import load_book
from lobcp.experiment import prepare, run_all_policies
from lobcp.metrics import summarize
from lobcp.report import markdown_tables, summarize_runs
from lobcp.screen import find_shocks
from lobcp.stream import StreamConfig

STEPS_PER_MIN = 600  # 100 ms grid


def utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def recorded_range(root: Path, symbol: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    hours = sorted({p.name[:11] for p in root.glob(f"*/{symbol}/*.jsonl.gz")})
    if not hours:
        raise SystemExit(f"no recordings for {symbol} under {root}")
    first = pd.to_datetime(hours[0], format="%Y%m%d_%H", utc=True)
    last = pd.to_datetime(hours[-1], format="%Y%m%d_%H", utc=True) + pd.Timedelta(hours=1)
    return first, last


def run_window(root, symbol, center, kind, name, rules, cfg) -> list[dict] | str:
    w = rules["window"]
    before = w["train_min"] + w["cal_min"] + w["pre_live_min"]
    start = center - pd.Timedelta(minutes=before)
    end = center + pd.Timedelta(minutes=w["post_min"])
    try:
        book = load_book(root, symbol, start, end)
    except FileNotFoundError as e:
        return str(e)
    if book["gap"].mean() > w["max_gap_share"]:
        return f"feed gaps cover {book['gap'].mean():.1%} of the window"
    n_train = w["train_min"] * STEPS_PER_MIN - 200  # leave room for feature warm-up
    n_cal = w["cal_min"] * STEPS_PER_MIN - cfg.embargo - cfg.h
    at = int(np.searchsorted(book["time"].astype("int64").to_numpy(), center.value))
    shifts = [(at, "event")] if kind != "calm" else []
    P = prepare(book, cfg, n_train, n_cal, shifts=shifts, step_seconds=0.1, theta_rule=rules["theta_rule"])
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
