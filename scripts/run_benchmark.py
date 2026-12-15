"""Synthetic benchmark: every policy x scenario x seed, then means with bootstrap CIs.

    python scripts/run_benchmark.py --seeds 20 --jobs 4

Writes results/benchmark/{runs.csv, summary.csv, summary.md, h1.json, events.json}
and results/benchmark/traces/<scenario>_seed<k>.npz (per-step traces for plots).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from suretick.experiment import prepare_synthetic, run_all_policies
from suretick.metrics import summarize
from suretick.report import markdown_tables, summarize_runs
from suretick.stream import StreamConfig

SCENARIOS = ["null", "covariate_only", "concept_only", "both", "recurring"]
# Run on request, outside the standard benchmark:
#   python scripts/run_benchmark.py --scenarios crash --out results/benchmark_crash
EXTRA = ["crash"]
H1_HORIZON = 3000  # a KS alarm "leads to" a perf alarm / accuracy loss within 5 min


def h1_records(ours, static, pre_acc: float, scenario: str, seed: int) -> list[dict]:
    """For every KS alarm of our policy: did a CUSUM alarm follow, and did the static
    model's accuracy actually drop (by >= 2 points) in the next H1_HORIZON steps?"""
    cusum = np.array(ours.alarms("cusum"))
    out = []
    for a in ours.alarms("ks"):
        hi = min(a + H1_HORIZON, static.end)
        acc = float(np.mean(static.pred[a:hi] == static.y[a:hi]))
        out.append(
            {
                "scenario": scenario,
                "seed": seed,
                "t": a,
                "perf_alarm_followed": bool(((cusum >= a) & (cusum < hi)).any()),
                "accuracy_loss_followed": pre_acc - acc >= 0.02,
            }
        )
    return out


def run_one(args) -> dict:
    scenario, seed, out_dir = args
    cfg = StreamConfig()
    P = prepare_synthetic(scenario, seed, cfg)
    results = run_all_policies(P, cfg, seed)

    rows, events = [], {}
    for name, r in results.items():
        m = summarize(r, P.shifts, P.step_seconds, alpha=cfg.alpha, econ=P.econ)
        rows.append({"scenario": scenario, "seed": seed, **m})
        events[name] = r.events
    static = results["static"]
    pre_acc = next(r for r in rows if r["policy"] == "static")["pre.accuracy"]
    h1 = h1_records(results["shift_aware"], static, pre_acc, scenario, seed)

    if seed < 3:  # keep per-step traces for figures
        trace = {"y": P.y, "start": P.start, "end": static.end, "shifts": np.array([s for s, _ in P.shifts])}
        for name, r in results.items():
            trace[f"{name}.pred"] = r.pred
            trace[f"{name}.covered"] = r.sets[np.arange(len(P.y)), np.maximum(P.y, 0)]
            trace[f"{name}.size"] = r.sets.sum(1)
            trace[f"{name}.abstain"] = r.abstain
            trace[f"{name}.alpha"] = r.alpha_t
        np.savez_compressed(out_dir / "traces" / f"{scenario}_seed{seed}.npz", **trace)
    return {"rows": rows, "events": {f"{scenario}/{seed}": events}, "h1": h1}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=SCENARIOS + EXTRA)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("results/benchmark"))
    a = ap.parse_args()
    (a.out / "traces").mkdir(parents=True, exist_ok=True)

    tasks = [(sc, s, a.out) for sc in a.scenarios for s in range(a.seeds)]
    t0 = time.time()
    rows, events, h1 = [], {}, []
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i, res in enumerate(pool.map(run_one, tasks), 1):
            rows += res["rows"]
            events.update(res["events"])
            h1 += res["h1"]
            print(f"[{i}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out / "runs.csv", index=False)
    summary = summarize_runs(df)
    summary.to_csv(a.out / "summary.csv", index=False)
    (a.out / "summary.md").write_text(
        f"# Synthetic benchmark ({a.seeds} seeds; mean [95% bootstrap CI])\n"
        + markdown_tables(summary, a.scenarios)
    )
    (a.out / "events.json").write_text(json.dumps(events))
    h1_df = pd.DataFrame(h1)
    h1_out = {"ks_alarms": len(h1_df)}
    if len(h1_df):
        h1_out.update(
            {
                "share_without_perf_alarm": float(1 - h1_df.perf_alarm_followed.mean()),
                "share_without_accuracy_loss": float(1 - h1_df.accuracy_loss_followed.mean()),
                "by_scenario": h1_df.groupby("scenario")[["perf_alarm_followed", "accuracy_loss_followed"]]
                .mean()
                .to_dict(),
            }
        )
    (a.out / "h1.json").write_text(json.dumps(h1_out, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
