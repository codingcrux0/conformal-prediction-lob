"""Trust-layer benchmark: does wrapping a forecaster in ``TrustLayer`` earn more?

    python scripts/run_trust.py --seeds 20 --jobs 4

For every scenario x seed it takes three forecasting systems and scores the same market-maker
value (``metrics.py``: ticks per step from pulling the quote the forecast says is stale) under
four ways of acting on them:

* ``argmax``        act on every forecast (what a naive desk does);
* ``commit``        the existing commit rule alone (act when the top guess is reliable lately);
* ``stand_down``    commit rule + trust layer, adapter off (it only stops acting when the
                    model breaks, and resumes when it recovers);
* ``trust``         the full trust layer (stand down, then remap the model's outputs to the new
                    market, then hand back to the model when it recovers).

Systems: ``static`` (a LightGBM model trained once and never touched, standing in for a firm's
frozen production model), ``shift_aware`` and ``regime_bank`` (our adaptive systems, which
retrain themselves). Writing: results/trust/{runs.csv, summary.csv, summary.md}.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from suretick.conformal import commit_decisions
from suretick.experiment import prepare_synthetic
from suretick.metrics import phases, side_value_steps
from suretick.models import make_model
from suretick.realdata import STEPS_PER_MIN, event_windows, prepare_window
from suretick.report import summarize_runs
from suretick.stream import POLICIES, StreamConfig, run_stream
from suretick.trust import TrustConfig, TrustLayer, replay

SCENARIOS = ["null", "covariate_only", "concept_only", "both", "recurring", "signal_lost"]
SYSTEMS = ("static", "shift_aware", "regime_bank")
DURING = 3000  # steps after a shift counted as "during" (the time a full retrain needs)


def event_rows(events: list[dict], start: int, shifts: list[tuple[int, str]], end: int, kind: str) -> list:
    return sorted(start + e["t"] for e in events if e["type"] == kind)


def one(args) -> list[dict]:
    scenario, seed = args
    cfg = StreamConfig()
    return evaluate(prepare_synthetic(scenario, seed, cfg), scenario, seed, seed, cfg, DURING)


def one_real(args) -> list[dict]:
    """One pre-registered real window (configs/events.yaml). Settings are the synthetic ones:
    nothing here was tuned on real data."""
    center, kind, name, root, rules = args
    cfg = StreamConfig(h=rules["horizon_steps"])
    P = prepare_window(root, rules["symbol"], center, rules, cfg, None if kind == "calm" else "event")
    if isinstance(P, str):
        print(f"skipped {name}: {P}", flush=True)
        return []
    return evaluate(P, kind, name, 0, cfg, 5 * STEPS_PER_MIN)


def evaluate(P, scenario: str, label, seed: int, cfg: StreamConfig, during: int) -> list[dict]:
    """Score every system under every way of acting, phase by phase, on one prepared stream."""
    end = len(P.y) - cfg.h
    idx = np.arange(P.start, end)
    mv, hs = P.move[idx], P.half_spread[idx]
    base = make_model("lightgbm", seed=seed).fit(P.X[P.train], P.y[P.train])
    cal_probs = base.predict_proba(P.X[P.cal])
    streams = {"static": np.full((len(P.y), 3), np.nan)}
    streams["static"][P.cal.start :] = base.predict_proba(P.X[P.cal.start :])
    common = dict(X=P.X, y=P.y, cfg=cfg, train=P.train, cal=P.cal, start=P.start, seed=seed)
    for name in SYSTEMS[1:]:
        streams[name] = run_stream(policy=POLICIES[name], **common).probs

    cuts = [s for s, _ in P.shifts if P.start < s < end]
    names = [n for s, n in P.shifts if P.start < s < end]
    ph = phases(SimpleNamespace(start=P.start, end=end), P.shifts, during)
    calm_end = cuts[0] if cuts else end
    calm_hours = (calm_end - P.start) * P.step_seconds / 3600
    rows = []
    for system, probs in streams.items():
        pred = probs[idx].argmax(1)
        argmax_side = np.where(pred == 2, 1, np.where(pred == 0, -1, 0))
        com = commit_decisions(probs, P.y, P.start, end, cfg.h)[idx]
        variants = {"argmax": argmax_side, "commit": np.where(com, argmax_side, 0)}
        traces = {}
        for label, adapt in (("stand_down", False), ("trust", True)):
            layer = TrustLayer(TrustConfig(adapt=adapt, horizon=cfg.h, seed=seed)).calibrate(
                cal_probs, P.y[P.cal]
            )
            traces[label] = replay(layer, probs, P.y, P.start, end, cfg.h)
            variants[label] = traces[label].side
        for variant, side in variants.items():
            v = side_value_steps(side, mv, hs)
            row = {"scenario": scenario, "seed": label, "policy": f"{system}+{variant}"}
            row["all.value"] = float(v.mean())
            row["all.act_rate"] = float((side != 0).mean())
            for name, lo, hi in ph:
                row[f"{name}.value"] = float(v[lo - P.start : hi - P.start].mean())
            if variant in traces:
                tr = traces[variant]
                row["all.standdown_share"] = float(tr.standing_down.mean())
                row["all.adapted_share"] = float((tr.state == "adapted").mean())
                ev = tr.events
                row["calm.false_standdowns_per_h"] = (
                    sum(1 for r in event_rows(ev, P.start, P.shifts, end, "stand_down") if r < calm_end)
                    / calm_hours
                )
                for i, (s, name) in enumerate(zip(cuts, names)):
                    nxt = cuts[i + 1] if i + 1 < len(cuts) else end
                    for kind in ("stand_down", "adapted", "recovered"):
                        hit = [r for r in event_rows(ev, P.start, P.shifts, end, kind) if s <= r < nxt]
                        row[f"delay_s.{name}.{kind}"] = (hit[0] - s) * P.step_seconds if hit else np.nan
            rows.append(row)
    return rows


def table(summary: pd.DataFrame, scenario: str, metrics: list[str]) -> str:
    s = summary[summary.scenario == scenario]
    pols = list(s.policy.unique())
    lines = [f"\n### Scenario: {scenario}\n", "| policy | " + " | ".join(metrics) + " |"]
    lines.append("|---|" + "---|" * len(metrics))
    for p in pols:
        cells = []
        for m in metrics:
            r = s[(s.policy == p) & (s.metric == m)]
            cells.append(
                ""
                if r.empty
                else f"{r['mean'].iloc[0]:+.3f} [{r['ci_lo'].iloc[0]:+.3f}, {r['ci_hi'].iloc[0]:+.3f}]"
            )
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_cached(task, real: bool, cache: Path) -> list[dict]:
    """Run one task, or read it back if an earlier (interrupted) run already finished it."""
    label = f"{task[1]}__{task[2]}" if real else f"{task[0]}__{task[1]}"
    path = cache / (re.sub(r"[^A-Za-z0-9_.-]+", "-", label) + ".json")
    if path.exists():
        return json.loads(path.read_text())
    rows = (one_real if real else one)(task)
    path.write_text(json.dumps(rows))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=SCENARIOS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--real", action="store_true", help="the pre-registered real windows instead")
    ap.add_argument("--calm", type=int, default=4, help="with --real: calm windows to add")
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--rules", type=Path, default=Path("configs/events.yaml"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.out = a.out or Path("results/trust_real" if a.real else "results/trust")
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / "partial"  # one file per finished task, so an interrupted run can resume
    cache.mkdir(exist_ok=True)
    if a.real:
        rules = yaml.safe_load(a.rules.read_text())
        wins = event_windows(a.root, rules, a.calm)
        tasks = [(c, k, n, a.root, rules) for c, k, n in wins]
        a.scenarios = list(dict.fromkeys(k for _, k, _ in wins))
        a.seeds = len(tasks)
    else:
        tasks = [(sc, s) for sc in a.scenarios for s in range(a.first_seed, a.first_seed + a.seeds)]
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i, res in enumerate(pool.map(partial(run_cached, real=a.real, cache=cache), tasks), 1):
            rows += res
            print(f"[{i}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "runs.csv", index=False)
    summary = summarize_runs(df)
    summary.to_csv(a.out / "summary.csv", index=False)
    unit = "windows" if a.real else "seeds"
    md = [f"# Trust layer benchmark ({a.seeds} {unit}; mean [95% bootstrap CI]; value in ticks per step)\n"]
    for sc in a.scenarios:
        have = set(summary[summary.scenario == sc].metric)
        cols = ["all.value"] + [m for m in sorted(have) if m.endswith(".value") and m != "all.value"]
        md.append(table(summary, sc, cols))
        cols = [
            m
            for m in (
                "all.act_rate",
                "all.standdown_share",
                "all.adapted_share",
                "calm.false_standdowns_per_h",
            )
            if m in have
        ]
        cols += sorted(m for m in have if m.startswith("delay_s."))
        md.append(table(summary, sc, cols))
    (a.out / "summary.md").write_text("\n".join(md))
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
