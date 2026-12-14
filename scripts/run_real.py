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

import pandas as pd
import yaml

from suretick.experiment import run_all_policies
from suretick.metrics import summarize
from suretick.realdata import STEPS_PER_MIN, event_windows, prepare_window, recorded_range
from suretick.report import markdown_tables, summarize_runs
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

    windows = event_windows(a.root, rules, a.calm, not a.no_shocks, a.center)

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
