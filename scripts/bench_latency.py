"""Per-prediction latency of the hot path on one CPU core.

    python scripts/bench_latency.py --n 5000

Hot path for one new snapshot: incremental features (``OnlineFeatures``), LightGBM class
probabilities, then the conformal set (q_hat lookup, weighted by a density ratio, the
most expensive case). Monitors run off the hot path and are timed separately.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

from suretick.conformal import Calibrator, DensityRatio, lac_scores  # noqa: E402
from suretick.data.synthetic import generate, make_scenario  # noqa: E402
from suretick.experiment import prepare  # noqa: E402
from suretick.models import make_model  # noqa: E402
from suretick.monitors import DomainAUCMonitor, KSMonitor  # noqa: E402
from suretick.online import OnlineFeatures  # noqa: E402
from suretick.stream import StreamConfig  # noqa: E402


def pct(x: list[float]) -> str:
    a = np.array(x) * 1e3
    return f"P50 {np.percentile(a, 50):.3f} ms | P99 {np.percentile(a, 99):.3f} ms | max {a.max():.3f} ms"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    cfg = StreamConfig()
    sc = make_scenario("both")
    book = generate(sc, 0)
    P = prepare(book, cfg, 5800, 1990, sc.shifts())
    model = make_model("lightgbm").fit(P.X[P.train], P.y[P.train])
    booster = model.model_.booster_
    calib = Calibrator(lac_scores(model.predict_proba(P.X[P.cal]), P.y[P.cal]))
    dr = DensityRatio().fit(P.X[P.cal], P.X[P.start : P.start + cfg.window])
    w_calib = Calibrator(calib.sorted_scores, dr(P.X[P.cal]))
    coef = dr.clf_[-1].coef_[0] / dr.clf_[0].scale_
    icpt = dr.clf_[-1].intercept_[0] - coef @ dr.clf_[0].mean_

    side = {
        s: book[[f"{s}_{i}" for i in range(1, 6)]].to_numpy()
        for s in ("bid_px", "bid_sz", "ask_px", "ask_sz")
    }
    online = OnlineFeatures(levels=5, h=cfg.h, tick=0.01)
    for t in range(P.start - 200, P.start):  # warm the ring buffers
        online.update(side["bid_px"][t], side["bid_sz"][t], side["ask_px"][t], side["ask_sz"][t])
    t_feat, t_model, t_set, t_total = [], [], [], []
    for t in range(P.start, P.start + a.n):
        t0 = time.perf_counter()
        x = online.update(side["bid_px"][t], side["bid_sz"][t], side["ask_px"][t], side["ask_sz"][t])[None]
        t1 = time.perf_counter()
        p = booster.predict(x)[0]
        t2 = time.perf_counter()
        w = float(np.clip(np.exp(x[0] @ coef + icpt) * dr.prior_, dr.lo, dr.hi))
        s = (1.0 - p) <= w_calib.q_hat(0.1, w)
        t3 = time.perf_counter()
        t_feat.append(t1 - t0)
        t_model.append(t2 - t1)
        t_set.append(t3 - t2)
        t_total.append(t3 - t0)
    assert s.dtype == bool and np.isfinite(x).all()

    print(f"features  {pct(t_feat)}")
    print(f"LightGBM  {pct(t_model)}")
    print(f"conformal {pct(t_set)}")
    print(f"TOTAL     {pct(t_total)}   (budget: P99 <= 1 ms)")
    print(f"model + conformal only: P99 {np.percentile(np.add(t_model, t_set), 99) * 1e3:.3f} ms")

    ref = P.X[P.train.start : P.cal.stop]
    ks = KSMonitor(ref, cfg.window, n_perm=50)
    auc = DomainAUCMonitor(ref, cfg.window, n_perm=20)
    cur = P.X[P.start : P.start + cfg.window]
    t_ks, t_auc = [], []
    for _ in range(200):
        t0 = time.perf_counter()
        ks.check(cur)
        t_ks.append(time.perf_counter() - t0)
    for _ in range(50):
        t0 = time.perf_counter()
        auc.check(cur)
        t_auc.append(time.perf_counter() - t0)
    print(f"off hot path: KS check {pct(t_ks)}; AUC check {pct(t_auc)}")


if __name__ == "__main__":
    main()
