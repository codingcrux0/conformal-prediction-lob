"""Do the monitors' false-alarm controls hold on a calm market (no shift at all)?

    python scripts/check_calibration.py --seeds 10

For each seed of the ``null`` scenario it reports, per monitor check:
* KS exceedance rate with the block-permutation threshold (should be ~ ks_alpha);
* KS exceedance rate with the textbook i.i.d. threshold (over-alarms: autocorrelation);
* alarm episodes per hour for both, for the domain-classifier AUC monitor, and CUSUM
  false alarms per hour vs. its ARL0 target.
"""

from __future__ import annotations

import argparse

import numpy as np

from suretick.conformal import lac_scores
from suretick.experiment import prepare_synthetic
from suretick.models import make_model, out_of_fold_proba
from suretick.monitors import (
    CUSUM,
    DomainAUCMonitor,
    KSMonitor,
    calibrate_arl0,
    domain_auc,
    max_ks,
    mean_uncertainty,
    naive_ks_threshold,
)
from suretick.stream import StreamConfig


def episodes(above: np.ndarray, persist: int) -> int:
    """Number of runs of >= persist consecutive True values (one alarm per run)."""
    count, run = 0, 0
    for a in above:
        run = run + 1 if a else 0
        count += run == persist
    return count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    cfg = StreamConfig()
    rows = []
    for seed in range(a.seeds):
        P = prepare_synthetic("null", seed, cfg)
        ref = P.X[P.train.start : P.cal.stop]
        rng = np.random.default_rng(seed)
        ks = KSMonitor(ref, cfg.window, cfg.ks_alpha, cfg.n_perm, cfg.ks_persist, rng)
        naive = naive_ks_threshold(len(ref), cfg.window, ref.shape[1], cfg.ks_alpha)
        end = len(P.y) - cfg.h
        stats = np.array(
            [
                max_ks(ks.ref_sorted, P.X[t - cfg.window + 1 : t + 1])[0]
                for t in range(P.start, end, cfg.mon_stride)
            ]
        )
        hours = (end - P.start) * P.step_seconds / 3600
        auc = DomainAUCMonitor(ref, cfg.window, cfg.auc_alpha, cfg.n_perm // 4, cfg.auc_persist, rng)
        aucs = np.array(
            [
                domain_auc(auc.ref_sample, P.X[t - cfg.window + 1 : t + 1])
                for t in range(P.start, end, cfg.auc_stride)
            ]
        )

        def factory(seed=seed):
            return make_model(cfg.model, seed=seed)

        model = factory().fit(P.X[P.train], P.y[P.train])
        oof = out_of_fold_proba(factory, P.X[P.train], P.y[P.train], cfg.oof_folds, cfg.embargo)
        oof_s = lac_scores(oof, P.y[P.train])
        cal_s = lac_scores(model.predict_proba(P.X[P.cal]), P.y[P.cal])
        hist = np.r_[oof_s, cal_s]
        mu, sd = float(hist.mean()), float(hist.std())
        H, _ = calibrate_arl0(
            CUSUM.vector_step(mu, sd, cfg.cusum_k),
            np.zeros(200),
            hist,
            cfg.arl0,
            np.linspace(0.5, 80, 160),
            cfg.block,
            200,
            rng,
            mean_sd=mean_uncertainty([oof_s, cal_s], cfg.mean_batch),
        )
        cusum = CUSUM(mu, sd, cfg.cusum_k, H)
        live = lac_scores(model.predict_proba(P.X[P.start : end]), P.y[P.start : end])
        n_cusum = sum(cusum.update(s) for s in live)

        rows.append(
            [
                np.mean(stats > ks.threshold),
                np.mean(stats > naive),
                episodes(stats > ks.threshold, cfg.ks_persist) / hours,
                episodes(stats > naive, cfg.ks_persist) / hours,
                episodes(aucs > auc.threshold, cfg.auc_persist) / hours,
                n_cusum / hours,
            ]
        )
        print(f"seed {seed}: " + "  ".join(f"{v:.3f}" for v in rows[-1]), flush=True)

    m = np.mean(rows, axis=0)
    target_fa = 3600 / (cfg.arl0 * P.step_seconds)
    print(
        f"\nKS exceedance per check: permutation {m[0]:.4f} (target {cfg.ks_alpha}), naive i.i.d. {m[1]:.4f}"
    )
    print(f"KS alarms per hour:      permutation {m[2]:.2f}, naive i.i.d. {m[3]:.2f}")
    print(f"AUC alarms per hour:     {m[4]:.2f}")
    print(f"CUSUM false alarms/hour: {m[5]:.2f} (ARL0 target implies {target_fa:.2f})")


if __name__ == "__main__":
    main()
