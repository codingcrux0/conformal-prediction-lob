"""End-to-end MVP simulation comparing Static, KS-Retrain, and Shift-Type-Aware Conformal."""

from __future__ import annotations

from collections import deque
from typing import Any
import numpy as np
import pandas as pd

from src.conformal.aci import AdaptiveConformalClassifier
from src.conformal.router import ShiftAwareRouter
from src.data.synthetic_lob import SyntheticShiftSchedule, generate_synthetic_lob
from src.features.lob_features import (
    build_lob_features,
    estimate_deadband,
    make_direction_labels,
)
from src.models.baselines import (
    LogisticBaseline,
    MajorityClassBaseline,
    PersistenceBaseline,
)
from src.models.lgbm_forecaster import LightGBMForecaster
from src.monitoring.feature_monitor import FeatureMonitor
from src.monitoring.maturity_gate import LabelMaturityGate
from src.monitoring.perf_monitor import CUSUMPerformanceMonitor


def _rolling_mean(values: list[float], window: int = 80) -> list[float | None]:
    arr = np.asarray(values, dtype=float)
    out: list[float | None] = []
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        chunk = arr[start : i + 1]
        valid = chunk[~np.isnan(chunk)]
        out.append(round(float(np.mean(valid)), 4) if len(valid) else None)
    return out


def run_simulation(
    seed: int = 42,
    aci_gamma: float = 0.05,
    cusum_h: float = 12.0,
    n_steps: int = 3000,
) -> dict[str, Any]:
    """Run full prequential simulation across baselines and shift-type-aware adaptation."""
    schedule = SyntheticShiftSchedule(
        n_steps=n_steps,
        covariate_shift_step=int(n_steps * 0.40),
        concept_shift_step=int(n_steps * 0.67),
        seed=seed,
    )
    raw = generate_synthetic_lob(schedule)
    X_df = build_lob_features(raw, n_levels=schedule.n_levels)

    # Purged/embargoed initial splits (embargo >= h)
    train_end = 800
    embargo = 5
    calib_start = train_end + embargo
    calib_end = 1005
    stream_start = calib_end + embargo

    theta = estimate_deadband(raw, train_end_idx=train_end, spread_mult=0.25)
    y_series = make_direction_labels(raw, horizon_steps=1, theta=theta)

    # Drop final horizon row with NaN label
    valid_end = len(raw) - 1
    X_np = X_df.to_numpy(dtype=float)
    y_np = y_series.iloc[:valid_end].to_numpy(dtype=float).astype(int)

    X_train = X_df.iloc[:train_end]
    y_train = y_np[:train_end]
    X_calib = X_df.iloc[calib_start:calib_end]
    y_calib = y_np[calib_start:calib_end]

    # 1. Static baselines comparison on calm calibration slice
    baseline_scores: dict[str, float] = {}
    for name, model in [
        ("Majority Class", MajorityClassBaseline()),
        ("Persistence", PersistenceBaseline()),
        ("Logistic Regression", LogisticBaseline()),
        ("LightGBM", LightGBMForecaster(random_state=seed)),
    ]:
        model.fit(X_train, y_train)
        preds = model.predict(X_calib)
        baseline_scores[name] = round(float(np.mean(preds == y_calib)), 4)

    # Initialize three strategies from the exact same initial LightGBM & calibration set
    static_model = LightGBMForecaster(random_state=seed).fit(X_train, y_train)
    ks_model = LightGBMForecaster(random_state=seed).fit(X_train, y_train)
    aware_model = LightGBMForecaster(random_state=seed).fit(X_train, y_train)

    init_calib_probs = static_model.predict_proba(X_calib)
    init_calib_scores = np.array(
        [1.0 - float(init_calib_probs[i, y_calib[i]]) for i in range(len(y_calib))]
    )

    static_conformal = AdaptiveConformalClassifier(
        init_calib_scores, target_alpha=0.10, gamma=0.0, min_calib_size=50
    )
    ks_conformal = AdaptiveConformalClassifier(
        init_calib_scores, target_alpha=0.10, gamma=0.0, min_calib_size=50
    )
    aware_conformal = AdaptiveConformalClassifier(
        init_calib_scores, target_alpha=0.10, gamma=aci_gamma, min_calib_size=50
    )

    # Monitors (reference = training window)
    feat_mon_ks = FeatureMonitor(
        X_np[:train_end], window_size=100, block_size=10, n_permutations=80, seed=seed
    )
    feat_mon_aware = FeatureMonitor(
        X_np[:train_end], window_size=100, block_size=10, n_permutations=80, seed=seed
    )
    perf_mon = CUSUMPerformanceMonitor(init_calib_scores, k=0.50, h=cusum_h)
    router = ShiftAwareRouter(
        feat_mon_aware, perf_mon, aware_conformal, cooldown_steps=140, weight_clip_max=5.0
    )

    gate_aware = LabelMaturityGate(horizon_steps=1)
    matured_x: deque[np.ndarray] = deque(maxlen=600)
    matured_y: deque[int] = deque(maxlen=600)
    for idx in range(calib_start, calib_end):
        matured_x.append(X_np[idx])
        matured_y.append(int(y_np[idx]))

    ks_matured_x: deque[np.ndarray] = deque(X_np[calib_start:calib_end], maxlen=450)
    ks_matured_y: deque[int] = deque([int(v) for v in y_np[calib_start:calib_end]], maxlen=450)

    # Logs for charts & metrics
    steps: list[int] = []
    acc_static, acc_ks, acc_aware = [], [], []
    cov_static, cov_ks, cov_aware = [], [], []
    abstain_aware, setsize_aware = [], []
    ks_trace, cusum_trace = [], []
    events: list[dict[str, Any]] = []

    ks_refits = 0
    aware_refits = 0
    aware_reweights = 0
    ks_false_alarms_calm = 0
    aware_false_alarms_calm = 0
    ks_last_refit = -200
    aware_calib_x = X_np[calib_start:calib_end]
    monitor_eval_every = 15
    refill_start_step: int | None = None
    refill_x: list[np.ndarray] = []
    refill_y: list[int] = []
    refill_train_size = 180
    refill_embargo = 5
    refill_calib_size = 90
    refill_total = refill_train_size + refill_embargo + refill_calib_size

    feature_names = list(X_df.columns)

    for t in range(stream_start, valid_end):
        x_row_df = X_df.iloc[t : t + 1]
        x_row = X_np[t]
        y_true_t = int(y_np[t])

        # --- 1. Hot-path predictions ---
        p_static = static_model.predict_proba(x_row_df)[0]
        set_static = static_conformal.predict_set(p_static)
        pred_static = int(np.argmax(p_static))

        p_ks = ks_model.predict_proba(x_row_df)[0]
        set_ks = ks_conformal.predict_set(p_ks)
        pred_ks = int(np.argmax(p_ks))

        p_aware = aware_model.predict_proba(x_row_df)[0]
        set_aware = aware_conformal.predict_set(p_aware)
        pred_aware = int(np.argmax(p_aware))

        # --- 2. Record hot-path outcomes ---
        steps.append(t)
        acc_static.append(1.0 if pred_static == y_true_t else 0.0)
        acc_ks.append(1.0 if pred_ks == y_true_t else 0.0)

        # For aware accuracy: track non-abstained accuracy when singleton, else NaN
        is_singleton = len(set_aware) == 1
        abstain_aware.append(0.0 if is_singleton else 1.0)
        setsize_aware.append(float(len(set_aware)))
        if is_singleton:
            acc_aware.append(1.0 if set_aware[0] == y_true_t else 0.0)
        else:
            acc_aware.append(float("nan"))

        cov_static.append(1.0 if y_true_t in set_static else 0.0)
        cov_ks.append(1.0 if y_true_t in set_ks else 0.0)
        cov_aware.append(1.0 if y_true_t in set_aware else 0.0)

        # --- 3. Push prediction to maturity gate ---
        gate_aware.push(step=t, x_row=x_row, probs=p_aware, pred_set=set_aware)

        # Grade matured predictions (t - h)
        matured = gate_aware.release_matured(current_step=t, y_lookup=y_np)
        perf_alarm = False
        cusum_val = perf_mon.stat
        for rec in matured:
            matured_x.append(rec.x_row)
            matured_y.append(rec.y_true)
            ks_matured_x.append(rec.x_row)
            ks_matured_y.append(rec.y_true)

            aware_conformal.update_online(rec.err)
            if refill_start_step is not None:
                refill_x.append(rec.x_row)
                refill_y.append(rec.y_true)
            else:
                p_res = perf_mon.update(rec.nonconformity)
                cusum_val = p_res.cusum_stat
                if p_res.alarm:
                    perf_alarm = True

        # Complete refit + disjoint recalibration once post-alarm refill buffer is full
        if refill_start_step is not None and len(refill_x) >= refill_total:
            xm = np.array(refill_x)
            ym = np.array(refill_y)
            tr_slice = xm[:refill_train_size]
            tr_y = ym[:refill_train_size]
            cal_st = refill_train_size + refill_embargo
            cal_slice = xm[cal_st:]
            cal_y_arr = ym[cal_st:]

            aware_model.fit(pd.DataFrame(tr_slice, columns=feature_names), tr_y)
            cal_probs = aware_model.predict_proba(pd.DataFrame(cal_slice, columns=feature_names))
            cal_scores = np.array(
                [1.0 - float(cal_probs[i, cal_y_arr[i]]) for i in range(len(cal_y_arr))]
            )
            aware_conformal.reset_calibration(cal_scores)
            aware_calib_x = cal_slice
            perf_mon.reset_baseline(cal_scores)
            feat_mon_aware.update_reference(tr_slice)
            aware_refits += 1
            events.append(
                {
                    "step": t,
                    "system": "Shift-Aware (Ours)",
                    "action": "refit",
                    "reason": (
                        f"Refilled {refill_train_size}+{refill_calib_size} post-alarm samples "
                        f"(alarm @ {refill_start_step}); refit & recalibrated"
                    ),
                }
            )
            refill_start_step = None
            refill_x.clear()
            refill_y.clear()
            cusum_val = 0.0

        # --- 4. Off-hot-path monitoring every `monitor_eval_every` steps ---
        if (t - stream_start) % monitor_eval_every == 0 and t >= stream_start + 100:
            X_recent = X_np[t - 100 : t]
            perf_alarm = perf_mon.stat >= perf_mon.h

            # Baseline: KS-triggered retrain
            ks_res = feat_mon_ks.evaluate(X_recent)
            if ks_res.alarm and (t - ks_last_refit) >= 140 and len(ks_matured_x) >= 350:
                ks_last_refit = t
                ks_refits += 1
                if t < schedule.covariate_shift_step:
                    ks_false_alarms_calm += 1
                xm = np.array(ks_matured_x)
                ym = np.array(ks_matured_y)
                split = int(len(xm) * 0.65)
                ks_model.fit(pd.DataFrame(xm[:split], columns=feature_names), ym[:split])
                cal_probs = ks_model.predict_proba(pd.DataFrame(xm[split:], columns=feature_names))
                cal_scores = np.array(
                    [1.0 - float(cal_probs[i, ym[split + i]]) for i in range(len(ym) - split)]
                )
                ks_conformal.reset_calibration(cal_scores)
                feat_mon_ks.update_reference(xm[:split])
                events.append(
                    {
                        "step": t,
                        "system": "KS-Retrain",
                        "action": "refit",
                        "reason": f"KS={ks_res.max_ks:.2f} (thr {ks_res.ks_threshold:.2f}), AUC={ks_res.domain_auc:.2f}",
                    }
                )

            # Ours: Shift-type-aware router (skip while already refilling post-alarm)
            if refill_start_step is None:
                action = router.step(
                    step_idx=t,
                    X_recent=X_recent,
                    X_calib=aware_calib_x,
                    perf_alarm=perf_alarm,
                    cusum_stat=cusum_val,
                )
                ks_val = action.max_ks

                if action.action == "reweight":
                    aware_reweights += 1
                    if t < schedule.covariate_shift_step:
                        aware_false_alarms_calm += 1
                    events.append(
                        {
                            "step": t,
                            "system": "Shift-Aware (Ours)",
                            "action": "reweight",
                            "reason": f"Feature shift only (KS={action.max_ks:.2f}, AUC={action.domain_auc:.2f}); kept model",
                        }
                    )
                elif action.action == "refit":
                    if t < schedule.covariate_shift_step:
                        aware_false_alarms_calm += 1
                    # Enter abstain-until-refilled mode so we never refit on stale pre-shift data
                    refill_start_step = t
                    refill_x.clear()
                    refill_y.clear()
                    aware_conformal.reset_calibration(np.array([], dtype=float))
                    events.append(
                        {
                            "step": t,
                            "system": "Shift-Aware (Ours)",
                            "action": "abstain",
                            "reason": f"CUSUM perf alarm ({action.cusum_stat:.2f} >= {cusum_h:.1f}); abstaining while refilling post-shift window",
                        }
                    )
            else:
                ks_val = ks_trace[-1] if ks_trace else 0.0
        else:
            ks_val = ks_trace[-1] if ks_trace else 0.0

        ks_trace.append(round(float(ks_val), 3))
        cusum_trace.append(round(float(cusum_val), 3))

    # Compute post-concept-shift recovery window metrics
    steps_arr = np.array(steps)
    post_mask = steps_arr >= (schedule.concept_shift_step + 300)
    cov_mask = (steps_arr >= schedule.covariate_shift_step) & (
        steps_arr < schedule.concept_shift_step
    )

    def _safe_mean(arr: list[float], mask: np.ndarray) -> float:
        vals = np.asarray(arr, dtype=float)[mask]
        valid = vals[~np.isnan(vals)]
        return round(float(np.mean(valid)), 4) if len(valid) else 0.0

    summary = {
        "baselines_calm": baseline_scores,
        "static": {
            "overall_acc": _safe_mean(acc_static, np.ones(len(steps), dtype=bool)),
            "cov_shift_acc": _safe_mean(acc_static, cov_mask),
            "post_concept_acc": _safe_mean(acc_static, post_mask),
            "overall_coverage": _safe_mean(cov_static, np.ones(len(steps), dtype=bool)),
            "post_concept_coverage": _safe_mean(cov_static, post_mask),
            "refits": 0,
        },
        "ks_retrain": {
            "overall_acc": _safe_mean(acc_ks, np.ones(len(steps), dtype=bool)),
            "cov_shift_acc": _safe_mean(acc_ks, cov_mask),
            "post_concept_acc": _safe_mean(acc_ks, post_mask),
            "overall_coverage": _safe_mean(cov_ks, np.ones(len(steps), dtype=bool)),
            "post_concept_coverage": _safe_mean(cov_ks, post_mask),
            "refits": ks_refits,
            "false_alarms_calm": ks_false_alarms_calm,
        },
        "shift_aware": {
            "overall_non_abstained_acc": _safe_mean(
                acc_aware, np.ones(len(steps), dtype=bool)
            ),
            "cov_shift_non_abstained_acc": _safe_mean(acc_aware, cov_mask),
            "post_concept_non_abstained_acc": _safe_mean(acc_aware, post_mask),
            "overall_coverage": _safe_mean(cov_aware, np.ones(len(steps), dtype=bool)),
            "post_concept_coverage": _safe_mean(cov_aware, post_mask),
            "abstention_rate": _safe_mean(abstain_aware, np.ones(len(steps), dtype=bool)),
            "mean_set_size": _safe_mean(setsize_aware, np.ones(len(steps), dtype=bool)),
            "refits": aware_refits,
            "reweights": aware_reweights,
            "false_alarms_calm": aware_false_alarms_calm,
        },
    }

    return {
        "meta": {
            "covariate_shift_step": schedule.covariate_shift_step,
            "concept_shift_step": schedule.concept_shift_step,
            "stream_start": stream_start,
            "n_steps": valid_end,
            "ks_threshold": round(feat_mon_aware.ks_threshold, 3),
            "cusum_threshold": cusum_h,
        },
        "summary": summary,
        "series": {
            "steps": steps[::5],
            "acc_static": _rolling_mean(acc_static)[::5],
            "acc_ks": _rolling_mean(acc_ks)[::5],
            "acc_aware": _rolling_mean(acc_aware)[::5],
            "cov_static": _rolling_mean(cov_static)[::5],
            "cov_aware": _rolling_mean(cov_aware)[::5],
            "abstain_aware": _rolling_mean(abstain_aware)[::5],
            "ks_stat": ks_trace[::5],
            "cusum_stat": cusum_trace[::5],
        },
        "events": events,
    }


if __name__ == "__main__":
    res = run_simulation()
    s = res["summary"]
    print("=== Calm Baselines ===")
    for k, v in s["baselines_calm"].items():
        print(f"  {k:20s}: {v:.3f}")
    print("\n=== Online Regime-Shift Comparison ===")
    print(f"  Static        | Post-Shift Acc={s['static']['post_concept_acc']:.3f} | Cov={s['static']['overall_coverage']:.3f} | Refits={s['static']['refits']}")
    print(f"  KS-Retrain    | Post-Shift Acc={s['ks_retrain']['post_concept_acc']:.3f} | Cov={s['ks_retrain']['overall_coverage']:.3f} | Refits={s['ks_retrain']['refits']}")
    print(
        f"  Ours (Aware)  | Post-Shift Acc={s['shift_aware']['post_concept_non_abstained_acc']:.3f} | "
        f"Cov={s['shift_aware']['overall_coverage']:.3f} | Abstain={s['shift_aware']['abstention_rate']:.3f} | "
        f"Refits={s['shift_aware']['refits']} | Reweights={s['shift_aware']['reweights']}"
    )
    print(f"\nEvents logged ({len(res['events'])}):")
    for ev in res["events"]:
        print(f"  step {ev['step']:4d} [{ev['system']}] {ev['action']}: {ev['reason']}")
