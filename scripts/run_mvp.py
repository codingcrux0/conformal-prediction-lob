"""Minimum viable demo (~1 minute): one synthetic stream, two injected shifts.

    python scripts/run_mvp.py

1. Predict short-term price direction: LightGBM vs. majority / persistence / logistic.
2. Detect the shifts (rolling KS with permutation thresholds, domain AUC, CUSUM).
3. React (KS-triggered retrain vs. our shift-type-aware policy) and compare recovery
   against a static model. Saves reports/figures/mvp_timeline.png.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from suretick.experiment import prepare_synthetic
from suretick.metrics import summarize
from suretick.models import make_model
from suretick.plots import timeline
from suretick.stream import POLICIES, StreamConfig, run_stream

SEED = 0


def main() -> None:
    cfg = StreamConfig()
    P = prepare_synthetic("both", SEED, cfg)
    at = {name: s for s, name in P.shifts}
    print(
        f"Stream: {len(P.y)} snapshots (100 ms), covariate shift at step {at['covariate']}, "
        f"concept shift at step {at['concept']}; dead-band theta = {P.theta:.2f} ticks\n"
    )

    print("1) Forecasters, accuracy on the calm live stretch before any shift")
    calm = slice(P.start, at["covariate"])
    ret_col = P.feature_names.index("ret_h_ticks")
    for name in ("majority", "persistence", "logistic", "lightgbm"):
        m = make_model(name, seed=SEED, ret_col=ret_col, theta=P.theta).fit(P.X[P.train], P.y[P.train])
        acc = np.mean(m.predict_proba(P.X[calm]).argmax(1) == P.y[calm])
        print(f"   {name:12s} {acc:.3f}")

    print("\n2-3) Detection, reaction and recovery")
    runs = {
        n: run_stream(P.X, P.y, POLICIES[n], cfg, P.train, P.cal, P.start, seed=SEED)
        for n in ("static", "ks_retrain", "shift_aware", "regime_bank")
    }
    for name, r in runs.items():
        m = summarize(r, P.shifts, P.step_seconds, econ=P.econ)
        print(f"\n   [{name}]")
        repeats = 0
        for i, e in enumerate(r.events):
            prev = r.events[i - 1] if i else None
            same_burst = (
                prev
                and e["type"] == "alarm"
                and prev["type"] == "alarm"
                and prev.get("kind") == e.get("kind")
                and e["t"] - prev["t"] < 300
            )
            if same_burst:  # collapse repeated alarms of one burst into a count
                repeats += 1
                continue
            if repeats:
                print(f"     {'':10s}  ... +{repeats} repeated alarms")
                repeats = 0
            extra = f" (kept {e['kept']} model)" if e["type"] == "refit" else ""
            secs = (e["t"] - P.start) * P.step_seconds
            print(f"     t={secs:7.1f}s  {e['type']:8s} {e.get('kind') or ''}{extra}")
        if repeats:
            print(f"     {'':10s}  ... +{repeats} repeated alarms")
        print(
            f"     accuracy after concept shift: {m['concept_after.accuracy']:.3f}  "
            f"coverage during it: {m['concept_during.coverage']:.3f}  "
            f"overall coverage: {m['all.coverage']:.3f}"
        )

    trace = {"y": P.y, "start": P.start, "end": runs["static"].end, "shifts": np.array(list(at.values()))}
    for name, r in runs.items():
        trace[f"{name}.pred"] = r.pred
        trace[f"{name}.covered"] = r.sets[np.arange(len(P.y)), np.maximum(P.y, 0)]
    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    timeline(trace, runs["regime_bank"].events, out / "mvp_timeline.png", list(at))
    print(f"\nFigure: {out / 'mvp_timeline.png'}")


if __name__ == "__main__":
    main()
