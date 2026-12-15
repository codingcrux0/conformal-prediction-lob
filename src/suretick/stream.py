"""Prequential (predict-then-learn) replay of a feature stream under one adaptation policy.

At every step t the engine, in this order:
1. receives the labels that matured now (predictions made at t - h) and feeds them to
   ACI and the performance monitor;
2. runs a scheduled refit / recalibration if one is due;
3. checks the feature monitors (every ``mon_stride`` steps);
4. predicts at t and issues a conformal prediction set (or abstains).

Every policy uses the same forecaster and the same refit routine (train on the most recent
matured window, calibrate on a disjoint later window), so policies differ only in *when*
and *how* they react. That is what makes the comparison fair.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .conformal import ACI, Calibrator, DensityRatio, lac_scores, prediction_sets
from .models import make_model, out_of_fold_proba
from .monitors import CUSUM, DomainAUCMonitor, KSMonitor, PageHinkley, calibrate_arl0, mean_uncertainty


class MaturityGate:
    """Holds each prediction until its label exists (h steps later). Releasing anything
    earlier would leak the future; tests check that it never does."""

    def __init__(self, h: int):
        self.h = h
        self._queue: deque[int] = deque()

    def push(self, t: int) -> None:
        self._queue.append(t)

    def pop_ready(self, now: int) -> list[int]:
        ready = []
        while self._queue and self._queue[0] + self.h <= now:
            ready.append(self._queue.popleft())
        return ready


@dataclass(frozen=True)
class StreamConfig:
    h: int = 10  # label horizon in steps (10 x 100 ms = 1 s)
    alpha: float = 0.10  # target miscoverage -> 90% coverage
    gamma: float = 0.005  # ACI step size
    model: str = "lightgbm"
    # feature monitors
    mon_stride: int = 10  # check P(x) every 10 steps (1 s)
    window: int = 300  # current window: 30 s
    block: int = 100  # bootstrap block for performance-monitor thresholds: 10 s
    ks_alpha: float = 0.002  # per-check level; with 3,600 checks/h this targets ~1 alarm/h
    ks_persist: int = 3
    auc_stride: int = 50
    auc_alpha: float = 0.005
    auc_persist: int = 2
    n_perm: int = 1000  # KS null draws (the AUC monitor uses n_perm // 4)
    # performance monitors
    cusum_k: float = 1.0
    arl0: float = 50_000  # target average steps between false alarms
    ph_delta: float = 0.005
    oof_folds: int = 5  # time-blocked folds for the out-of-sample error history
    mean_batch: int = 600  # batch length (1 min) for the uncertainty of the error baseline
    # reactions
    r_fit: int = 2000
    r_cal: int = 600
    embargo: int = 10  # must be >= h
    min_ess: float = 100.0  # minimum effective calibration size, else abstain
    w_lo: float = 0.05
    w_hi: float = 20.0
    # regime bank (policy "regime_bank"): keep past models, switch to the one that fits now
    bank_window: int = 300  # matured steps used to compare models (30 s)
    bank_margin: float = 0.06  # a model must beat the current one by this much (mean score)
    bank_batch: int = 30  # 3-s blocks for the switch test (labels overlap for h steps)
    bank_t: float = 3.0  # ... in both halves of the last 2 windows, and this many standard errors
    bank_dwell: int = 1200  # no new switch within 2 min of the last one (stops ping-pong)
    bank_max: int = 4

    def __post_init__(self):
        if self.embargo < self.h:
            raise ValueError("embargo must be >= h (purged splits)")

    @property
    def refit_delay(self) -> int:
        """Steps from trigger to refit: the whole new train + cal window must have matured."""
        return self.r_fit + self.embargo + self.r_cal + self.h


def bank_pick(scores: np.ndarray, cur: int, cfg: StreamConfig) -> int | None:
    """Which stored model to switch to, or None to stay.

    ``scores``: (models, rows) nonconformity of each stored model on the latest matured
    rows (two windows: 60 s). A model must beat the current one by ``bank_margin`` in
    *each* 30-s half (the gain persists) and by ``bank_t`` standard errors over the whole
    minute, measured on ``bank_batch``-row blocks (block means are close to independent;
    single rows are not, because labels overlap for h steps). Without this test two
    similar models swapped places on noise: 349 switches in 28 hours of live Bitcoin.
    """
    n_b = scores.shape[1] // cfg.bank_batch
    if n_b < 4:
        return None
    scores = scores[:, -n_b * cfg.bank_batch :]  # whole blocks of the newest rows
    gain = scores[cur] - scores  # > 0: that model fits better
    blocks = gain.reshape(len(scores), n_b, cfg.bank_batch).mean(axis=2)
    half = n_b // 2
    mean = blocks.mean(axis=1)
    se = blocks.std(axis=1, ddof=1) / np.sqrt(n_b)
    clear = (
        (blocks[:, :half].mean(axis=1) >= cfg.bank_margin)
        & (blocks[:, half:].mean(axis=1) >= cfg.bank_margin)
        & (mean >= cfg.bank_t * np.maximum(se, 1e-12))
    )
    clear[cur] = False
    return int(np.argmax(np.where(clear, mean, -np.inf))) if clear.any() else None


@dataclass(frozen=True)
class Policy:
    name: str
    conformal: str = "split"  # "split" (fixed alpha) or "aci"
    feature_monitor: str | None = None  # None, "ks", or "ks+auc"
    on_feature_alarm: str | None = None  # None, "refit", or "reweight"
    perf_monitor: str | None = None  # None, "cusum", or "page_hinkley"
    periodic_every: int | None = None
    regime_bank: bool = False  # keep every adopted model; switch back when a regime returns


POLICIES = {
    "static": Policy("static"),
    "aci_only": Policy("aci_only", conformal="aci"),
    "ks_retrain": Policy("ks_retrain", feature_monitor="ks", on_feature_alarm="refit"),
    "ph_retrain": Policy("ph_retrain", perf_monitor="page_hinkley"),
    "shift_aware": Policy(
        "shift_aware",
        conformal="aci",
        feature_monitor="ks+auc",
        on_feature_alarm="reweight",
        perf_monitor="cusum",
    ),
    "regime_bank": Policy(
        "regime_bank",
        conformal="aci",
        feature_monitor="ks+auc",
        on_feature_alarm="reweight",
        perf_monitor="cusum",
        regime_bank=True,
    ),
}


def periodic_policy(every: int) -> Policy:
    return Policy("periodic", periodic_every=every)


@dataclass
class StreamResult:
    policy: str
    start: int
    end: int
    y: np.ndarray
    probs: np.ndarray  # probabilities of the model live at each step
    sets: np.ndarray  # (T, 3) bool prediction sets
    abstain: np.ndarray  # bool
    alpha_t: np.ndarray
    monitors: tuple[str, ...] = ()  # alarm kinds this policy can raise
    events: list[dict] = field(default_factory=list)
    h: int = 10  # label horizon in steps
    cal_probs: np.ndarray | None = None  # the first model's probabilities on its calibration window

    @property
    def pred(self) -> np.ndarray:
        return self.probs.argmax(axis=1)

    def alarms(self, kind: str | None = None) -> list[int]:
        return [e["t"] for e in self.events if e["type"] == "alarm" and kind in (None, e["kind"])]

    def refits(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "refit"]

    def switches(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "switch"]


class _Engine:
    def __init__(self, X, y, policy: Policy, cfg: StreamConfig, seed: int, model_kwargs: dict):
        self.X, self.y, self.p, self.cfg = X, y, policy, cfg
        self.seed, self.model_kwargs = seed, model_kwargs
        self.rng = np.random.default_rng(seed)
        T = len(y)
        self.probs = np.full((T, 3), np.nan)
        self.sets = np.zeros((T, 3), dtype=bool)
        self.abstain = np.zeros(T, dtype=bool)
        self.alpha_hist = np.full(T, np.nan)
        self.events: list[dict] = []
        self.pending: dict | None = None
        self.aci = ACI(cfg.alpha, cfg.gamma) if policy.conformal == "aci" else None
        self.cusum_h = float("nan")
        self.ph_lambda: float | None = None
        self.bank: list[dict] = []  # heads: {"model", "probs"}; probs for every live row
        self.head: dict | None = None
        self.first_live: int | None = None
        self.last_switch = -(10**9)
        self.cal_probs0: np.ndarray | None = None

    # ------------------------------------------------------------------ fitting
    def fit(self, train: slice, cal: slice, now: int, model=None) -> None:
        """Train on ``train`` (or adopt an already trained ``model``), predict every row
        from ``now`` on, calibrate on ``cal`` and rebuild the monitors."""
        X, y, cfg = self.X, self.y, self.cfg
        assert train.stop + cfg.h <= now and cal.stop + cfg.h <= now, "unmatured labels used"
        self.model = model or self._new_model().fit(X[train], y[train])
        self.probs[now:] = self.model.predict_proba(X[now:])
        if self.p.regime_bank:
            self._register_head(now, cal.start)
        cal_probs = self.model.predict_proba(X[cal])
        if self.cal_probs0 is None:
            self.cal_probs0 = cal_probs
        self.cal_slice = cal
        self.cal_scores = lac_scores(cal_probs, y[cal])
        self.cal_acc = float(np.mean(cal_probs.argmax(1) == y[cal]))
        self.calib = Calibrator(self.cal_scores)
        self.w_test: np.ndarray | None = None
        self.ess_ok = True
        self.last_fit = now
        if self.aci:
            self.aci.reset()
        if self.p.perf_monitor:  # long honest error history: out-of-fold train + calibration
            oof = out_of_fold_proba(self._new_model, X[train], y[train], cfg.oof_folds, cfg.embargo)
            hist_probs, hist_y = np.vstack([oof, cal_probs]), np.r_[y[train], y[cal]]
        else:
            hist_probs, hist_y = cal_probs, y[cal]
        self._build_monitors(slice(train.start, cal.stop), hist_probs, hist_y, n_cal=len(cal_probs))

    def _new_model(self):
        return make_model(self.cfg.model, seed=self.seed, **self.model_kwargs)

    # ------------------------------------------------------------- regime bank
    def _register_head(self, now: int, cal_start: int) -> None:
        """Remember the model that was just adopted, with its predictions for every row
        from the first calibration window on (so it can be compared with other models on
        any recent matured window; those windows are out-of-sample for it)."""
        if self.first_live is None:
            self.first_live = cal_start
        probs = np.full((len(self.y), 3), np.nan)
        probs[self.first_live :] = self.model.predict_proba(self.X[self.first_live :])
        self.head = {"model": self.model, "probs": probs}
        self.bank.append(self.head)
        if len(self.bank) > self.cfg.bank_max:  # drop the oldest head that is not in use
            self.bank.pop(next(i for i, b in enumerate(self.bank) if b is not self.head))

    def _head_scores(self, head: dict, t: int) -> np.ndarray:
        """Nonconformity of a head on each row of the last two matured windows: lower is better."""
        w = slice(t - self.cfg.h - 2 * self.cfg.bank_window, t - self.cfg.h)
        return lac_scores(head["probs"][w], self.y[w])

    def maybe_switch(self, t: int) -> None:
        """If a stored model clearly fits the last 30 s of matured labels better than the
        one in use, switch to it at once (no retraining, no waiting for new labels)."""
        cfg = self.cfg
        if len(self.bank) < 2 or t - self.last_switch < max(cfg.bank_window, cfg.bank_dwell):
            return
        scores = np.vstack([self._head_scores(b, t) for b in self.bank])
        cur = next(i for i, b in enumerate(self.bank) if b is self.head)
        best = bank_pick(scores, cur, cfg)
        if best is None:
            return
        gain = float(scores[cur].mean() - scores[best].mean())
        self.head = self.bank[best]
        self.model = self.head["model"]
        self.probs[t:] = self.head["probs"][t:]
        cal = slice(t - cfg.h - cfg.r_cal, t - cfg.h)
        self.cal_slice = cal
        cal_probs = self.head["probs"][cal]
        self.cal_scores = lac_scores(cal_probs, self.y[cal])
        self.cal_acc = float(np.mean(cal_probs.argmax(1) == self.y[cal]))
        self.calib = Calibrator(self.cal_scores)
        self.w_test, self.ess_ok = None, True
        if self.aci:
            self.aci.reset()
        if self.cusum:
            self.cusum.S = 0.0
        if self.pending and self.pending["kind"] in ("cusum", "page_hinkley"):
            self.pending = None  # the stored model already fixes what the refit was for
        self.last_switch = t
        self.events.append({"t": t, "type": "switch", "kind": "bank", "head": best, "gain": gain})

    def recalibrate(self, now: int) -> None:
        """Keep the model, rebuild the calibration set from the latest matured window."""
        cfg = self.cfg
        cal = slice(now - cfg.h - cfg.r_cal, now - cfg.h)
        self.cal_slice = cal
        self.cal_scores = lac_scores(self.probs[cal], self.y[cal])
        self.calib = Calibrator(self.cal_scores)
        self.w_test, self.ess_ok = None, True
        if self.aci:
            self.aci.reset()

    def _build_monitors(self, ref: slice, hist_probs: np.ndarray, hist_y: np.ndarray, n_cal: int) -> None:
        """Feature monitors use the train+cal features as reference. Performance monitors
        are standardised and thresholded on the out-of-sample history (``hist_*``, whose
        last ``n_cal`` rows are the calibration window)."""
        p, cfg, X = self.p, self.cfg, self.X
        self.ks = self.auc = self.cusum = self.ph = None
        if p.feature_monitor:
            self.ks = KSMonitor(X[ref], cfg.window, cfg.ks_alpha, cfg.n_perm, cfg.ks_persist, self.rng)
            if p.feature_monitor == "ks+auc":
                self.auc = DomainAUCMonitor(
                    X[ref], cfg.window, cfg.auc_alpha, cfg.n_perm // 4, cfg.auc_persist, self.rng
                )
        scores = lac_scores(hist_probs, hist_y)
        if p.perf_monitor == "cusum":
            mu, sd = float(scores.mean()), float(scores.std())
            # Recomputed at every rebuild: a refit's history is short, so its baseline is
            # less certain and its threshold must be higher (a fixed one made alarms cascade).
            self.cusum_h, _ = calibrate_arl0(
                CUSUM.vector_step(mu, sd, cfg.cusum_k),
                np.zeros(200),
                scores,
                cfg.arl0,
                np.linspace(0.5, 80, 160),
                cfg.block,
                200,
                self.rng,
                mean_sd=mean_uncertainty([scores[:-n_cal], scores[-n_cal:]], cfg.mean_batch),
            )
            self.cusum = CUSUM(mu, sd, cfg.cusum_k, self.cusum_h)
        if p.perf_monitor == "page_hinkley":
            errs = (hist_probs.argmax(1) != hist_y).astype(float)
            if self.ph_lambda is None:
                self.ph_lambda, _ = calibrate_arl0(
                    PageHinkley.vector_step(cfg.ph_delta),
                    PageHinkley.vector_init(200),
                    errs,
                    cfg.arl0,
                    np.linspace(1, 150, 150),
                    cfg.block,
                    200,
                    self.rng,
                )
            self.ph = PageHinkley(cfg.ph_delta, self.ph_lambda)

    # ---------------------------------------------------------------- reactions
    def trigger(self, t: int, kind: str, action: str) -> None:
        """Schedule a refit (or a recalibration-only refill). A refit overrides a pending
        recalibration; anything else pending wins (no stacking of reactions)."""
        if self.pending and not (action == "refit" and self.pending["action"] == "recal"):
            return
        delay = self.cfg.refit_delay if action == "refit" else self.cfg.r_cal + self.cfg.h
        self.pending = {"trigger": t, "due": t + delay, "kind": kind, "action": action}

    def run_pending(self, t: int) -> None:
        job, cfg = self.pending, self.cfg
        self.pending = None
        if job["action"] == "recal":
            self.recalibrate(t)
            self.events.append({"t": t, "type": "recal", "kind": job["kind"]})
            return
        trig = job["trigger"]
        old_acc = float(np.mean(self.probs[trig : t - cfg.h].argmax(1) == self.y[trig : t - cfg.h]))
        ref_acc = self.cal_acc
        cal = slice(t - cfg.h - cfg.r_cal, t - cfg.h)
        train = slice(cal.start - cfg.embargo - cfg.r_fit, cal.start - cfg.embargo)
        # Champion vs challenger: both models are out-of-sample on the new calibration
        # window (the old one was live there, the new one never trained on it). Keep the
        # one with the lower mean nonconformity, so a refit can never make things worse
        # on fresh data. A small refit window would otherwise often lose to the old model.
        challenger = self._new_model().fit(self.X[train], self.y[train])
        new_score = lac_scores(challenger.predict_proba(self.X[cal]), self.y[cal]).mean()
        old_score = lac_scores(self.probs[cal], self.y[cal]).mean()
        if new_score < old_score:
            self.fit(train, cal, now=t, model=challenger)
        else:
            self.recalibrate(t)
            self.last_fit = t
            # The refit did not help, but if the performance alarm kept firing while we
            # waited, the problem is still there: try again on fresher data.
            later = [
                e["t"]
                for e in self.events
                if e["type"] == "alarm" and e["kind"] == job["kind"] and e["t"] > trig
            ]
            if later and job["kind"] in ("cusum", "page_hinkley"):
                self.pending = {
                    "trigger": later[-1],
                    "due": later[-1] + cfg.refit_delay,
                    "kind": job["kind"],
                    "action": "refit",
                }
        self.events.append(
            {
                "t": t,
                "type": "refit",
                "kind": job["kind"],
                "trigger": trig,
                "kept": "new" if new_score < old_score else "old",
                "old_acc_after_trigger": old_acc,
                "old_acc_ref": ref_acc,
            }
        )

    def reweight(self, t: int) -> None:
        """Covariate shift only: keep the model, reweight calibration scores by the
        estimated density ratio p_now(x) / p_cal(x) (weighted conformal)."""
        cfg, X = self.cfg, self.X
        dr = DensityRatio(cfg.w_lo, cfg.w_hi).fit(X[self.cal_slice], X[t - cfg.window + 1 : t + 1])
        self.calib = Calibrator(self.cal_scores, dr(X[self.cal_slice]))
        self.w_test = np.ones(len(self.y))
        self.w_test[t:] = dr(X[t:])
        self.ess_ok = self.calib.ess >= cfg.min_ess
        self.events.append({"t": t, "type": "reweight", "ess": self.calib.ess})
        if not self.ess_ok:  # too few comparable calibration rows: abstain and refill
            self.trigger(t, "low_ess", "recal")

    def on_feature_alarm(self, t: int, kind: str) -> None:
        self.events.append({"t": t, "type": "alarm", "kind": kind})
        if self.p.on_feature_alarm == "refit":
            self.trigger(t, kind, "refit")
        elif self.p.on_feature_alarm == "reweight" and self.pending is None:
            self.reweight(t)

    # --------------------------------------------------------------------- loop
    def run(self, start: int, end: int) -> None:
        X, y, cfg, p = self.X, self.y, self.cfg, self.p
        gate = MaturityGate(cfg.h)
        for t in range(start, end):
            for tp in gate.pop_ready(t):  # 1. matured labels
                if self.aci:
                    self.aci.update(not self.sets[tp, y[tp]])
                if self.cusum and self.cusum.update(1.0 - self.probs[tp, y[tp]]):
                    self.events.append({"t": t, "type": "alarm", "kind": "cusum"})
                    self.trigger(t, "cusum", "refit")
                if self.ph and self.ph.update(float(self.probs[tp].argmax() != y[tp])):
                    self.events.append({"t": t, "type": "alarm", "kind": "page_hinkley"})
                    self.trigger(t, "page_hinkley", "refit")

            if self.pending and t >= self.pending["due"]:  # 2. scheduled reaction
                self.run_pending(t)

            k = t - start  # 3. regime bank, then feature monitors
            if p.regime_bank and k % cfg.bank_window == 0:  # non-overlapping 30-s checks
                self.maybe_switch(t)
            if self.ks and k % cfg.mon_stride == 0:
                cur = X[t - cfg.window + 1 : t + 1]
                if self.ks.check(cur)[2]:
                    self.on_feature_alarm(t, "ks")
                if self.auc and k % cfg.auc_stride == 0 and self.auc.check(cur)[1]:
                    self.on_feature_alarm(t, "auc")
            if p.periodic_every and t - self.last_fit >= p.periodic_every:
                self.trigger(t, "periodic", "refit")

            alpha = self.aci.alpha_t if self.aci else cfg.alpha  # 4. predict
            w = 1.0 if self.w_test is None else self.w_test[t]
            s = prediction_sets(self.probs[t][None], self.calib.q_hat(alpha, w))[0]
            self.sets[t] = s
            self.abstain[t] = s.sum() != 1 or not self.ess_ok
            self.alpha_hist[t] = alpha
            gate.push(t)


def run_stream(
    X: np.ndarray,
    y: np.ndarray,
    policy: Policy,
    cfg: StreamConfig,
    train: slice,
    cal: slice,
    start: int,
    seed: int = 0,
    model_kwargs: dict | None = None,
) -> StreamResult:
    """Fit on ``train``, calibrate on ``cal``, then replay rows [start, len - h).

    ``X`` must be finite from ``train.start`` on; ``y`` holds classes (-1 = unknown)."""
    if not np.isfinite(X[train.start :]).all():
        raise ValueError("X has NaN/inf after train.start; trim the warm-up rows first")
    eng = _Engine(X, y, policy, cfg, seed, model_kwargs or {})
    eng.fit(train, cal, now=start)
    end = len(y) - cfg.h
    eng.run(start, end)
    monitors = {None: (), "ks": ("ks",), "ks+auc": ("ks", "auc")}[policy.feature_monitor]
    monitors += (policy.perf_monitor,) if policy.perf_monitor else ()
    return StreamResult(
        policy=policy.name,
        start=start,
        end=end,
        y=y,
        probs=eng.probs,
        sets=eng.sets,
        abstain=eng.abstain,
        alpha_t=eng.alpha_hist,
        monitors=monitors,
        events=eng.events,
        h=cfg.h,
        cal_probs=eng.cal_probs0,
    )
