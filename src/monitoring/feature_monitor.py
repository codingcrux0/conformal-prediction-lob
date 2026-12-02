"""Feature monitor P(x): rolling KS with block-permutation null + domain-classifier AUC."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FeatureMonitorResult:
    alarm: bool
    max_ks: float
    ks_threshold: float
    domain_auc: float
    top_feature_idx: int


class FeatureMonitor:
    """Monitors P(x) shift via block-permutation calibrated rolling KS + domain AUC."""

    def __init__(
        self,
        X_ref: np.ndarray,
        window_size: int = 120,
        block_size: int = 10,
        n_permutations: int = 150,
        alpha: float = 0.01,
        auc_threshold: float = 0.72,
        seed: int = 42,
    ) -> None:
        self.X_ref = np.asarray(X_ref, dtype=float)
        self.window_size = window_size
        self.block_size = block_size
        self.n_permutations = n_permutations
        self.alpha = alpha
        self.auc_threshold = auc_threshold
        self.rng = np.random.default_rng(seed)
        self.ks_threshold = self._calibrate_block_permutation_threshold()

    def _calibrate_block_permutation_threshold(self) -> float:
        """Estimate null max-KS quantile while preserving within-block autocorrelation."""
        n_ref, n_feat = self.X_ref.shape
        if n_ref < self.window_size + self.block_size:
            return 0.35

        # Split reference into contiguous blocks and permute block order
        n_blocks = n_ref // self.block_size
        trimmed = self.X_ref[: n_blocks * self.block_size].reshape(
            n_blocks, self.block_size, n_feat
        )
        win_blocks = max(2, self.window_size // self.block_size)

        null_max_ks = np.empty(self.n_permutations, dtype=float)
        for i in range(self.n_permutations):
            perm = self.rng.permutation(n_blocks)
            reordered = trimmed[perm].reshape(-1, n_feat)
            a = reordered[: win_blocks * self.block_size]
            b = reordered[-win_blocks * self.block_size :]
            max_stat = 0.0
            for col in range(n_feat):
                stat = float(ks_2samp(a[:, col], b[:, col]).statistic)
                if stat > max_stat:
                    max_stat = stat
            null_max_ks[i] = max_stat

        return float(np.quantile(null_max_ks, 1.0 - self.alpha))

    def update_reference(self, X_new_ref: np.ndarray) -> None:
        self.X_ref = np.asarray(X_new_ref, dtype=float)
        self.ks_threshold = self._calibrate_block_permutation_threshold()

    def evaluate(self, X_cur: np.ndarray) -> FeatureMonitorResult:
        """Compare recent window X_cur against reference X_ref."""
        X_cur = np.asarray(X_cur, dtype=float)
        ref_slice = self.X_ref[-min(len(self.X_ref), len(X_cur) * 3) :]

        ks_stats = np.array(
            [float(ks_2samp(ref_slice[:, j], X_cur[:, j]).statistic) for j in range(X_cur.shape[1])]
        )
        top_idx = int(np.argmax(ks_stats))
        max_ks = float(ks_stats[top_idx])

        # Fast 2-fold domain classifier AUC between reference and current window
        domain_auc = self._compute_domain_auc(ref_slice, X_cur)
        alarm = (max_ks > self.ks_threshold) or (domain_auc > self.auc_threshold)
        return FeatureMonitorResult(
            alarm=alarm,
            max_ks=max_ks,
            ks_threshold=self.ks_threshold,
            domain_auc=domain_auc,
            top_feature_idx=top_idx,
        )

    def _compute_domain_auc(self, X_a: np.ndarray, X_b: np.ndarray) -> float:
        n_sub = min(len(X_a), len(X_b), 200)
        if n_sub < 20:
            return 0.5
        Xa = X_a[-n_sub:]
        Xb = X_b[-n_sub:]
        X_all = np.vstack([Xa, Xb])
        y_all = np.concatenate([np.zeros(n_sub, dtype=int), np.ones(n_sub, dtype=int)])

        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
        oof_probs = np.zeros(len(y_all))
        for tr, va in cv.split(X_all, y_all):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
            clf.fit(X_all[tr], y_all[tr])
            oof_probs[va] = clf.predict_proba(X_all[va])[:, 1]
        return float(roc_auc_score(y_all, oof_probs))

    def estimate_density_ratios(
        self, X_calib: np.ndarray, X_cur: np.ndarray, clip_max: float = 5.0
    ) -> np.ndarray:
        """Estimate clipped importance weights p_cur(x) / p_ref(x) for weighted conformal."""
        X_calib = np.asarray(X_calib, dtype=float)
        X_cur = np.asarray(X_cur, dtype=float)
        if len(X_calib) < 10 or len(X_cur) < 10:
            return np.ones(len(X_calib), dtype=float)

        X_all = np.vstack([X_calib, X_cur])
        y_all = np.concatenate([np.zeros(len(X_calib)), np.ones(len(X_cur))])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
        clf.fit(X_all, y_all)

        p_cur = np.clip(clf.predict_proba(X_calib)[:, 1], 1e-3, 1.0 - 1e-3)
        odds = p_cur / (1.0 - p_cur)
        prior_ratio = len(X_calib) / max(len(X_cur), 1)
        weights = np.clip(odds * prior_ratio, 0.2, clip_max)
        return weights
