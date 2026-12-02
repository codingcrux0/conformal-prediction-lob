"""Shift-type-aware reaction router connecting monitors, model refit, and ACI."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.conformal.aci import AdaptiveConformalClassifier
from src.monitoring.feature_monitor import FeatureMonitor
from src.monitoring.perf_monitor import CUSUMPerformanceMonitor


@dataclass
class RouterAction:
    action: str  # "none" | "reweight" | "refit"
    feature_alarm: bool
    perf_alarm: bool
    max_ks: float
    domain_auc: float
    cusum_stat: float


class ShiftAwareRouter:
    """Routes alarms: feature-only -> reweight calibration; perf alarm -> refit + recalibrate."""

    def __init__(
        self,
        feature_monitor: FeatureMonitor,
        perf_monitor: CUSUMPerformanceMonitor,
        conformal: AdaptiveConformalClassifier,
        cooldown_steps: int = 120,
        weight_clip_max: float = 5.0,
    ) -> None:
        self.feature_monitor = feature_monitor
        self.perf_monitor = perf_monitor
        self.conformal = conformal
        self.cooldown_steps = cooldown_steps
        self.weight_clip_max = weight_clip_max
        self.last_refit_step = -cooldown_steps
        self.last_reweight_step = -cooldown_steps

    def step(
        self,
        step_idx: int,
        X_recent: np.ndarray,
        X_calib: np.ndarray,
        perf_alarm: bool,
        cusum_stat: float,
    ) -> RouterAction:
        feat_res = self.feature_monitor.evaluate(X_recent)

        if perf_alarm and (step_idx - self.last_refit_step) >= self.cooldown_steps:
            self.last_refit_step = step_idx
            return RouterAction(
                action="refit",
                feature_alarm=feat_res.alarm,
                perf_alarm=True,
                max_ks=feat_res.max_ks,
                domain_auc=feat_res.domain_auc,
                cusum_stat=cusum_stat,
            )

        if (
            feat_res.alarm
            and not perf_alarm
            and (step_idx - self.last_reweight_step) >= self.cooldown_steps // 2
        ):
            self.last_reweight_step = step_idx
            weights = self.feature_monitor.estimate_density_ratios(
                X_calib, X_recent, clip_max=self.weight_clip_max
            )
            self.conformal.set_weights(weights)
            return RouterAction(
                action="reweight",
                feature_alarm=True,
                perf_alarm=False,
                max_ks=feat_res.max_ks,
                domain_auc=feat_res.domain_auc,
                cusum_stat=cusum_stat,
            )

        return RouterAction(
            action="none",
            feature_alarm=feat_res.alarm,
            perf_alarm=perf_alarm,
            max_ks=feat_res.max_ks,
            domain_auc=feat_res.domain_auc,
            cusum_stat=cusum_stat,
        )
