"""Trust layer: wrap *any* forecaster and say, at every step, whether to act on it.

A market maker does not earn from forecasts, it earns from decisions made with them. The
decision that goes wrong in a regime shift is not "which way will the price move" but "is
this model still worth listening to, and if not, what now". ``TrustLayer`` answers that for
any model that returns class probabilities (down, flat, up): ours, a firm's own, or an
adaptive system that retrains itself.

Every step returns a ``Decision`` with one of three actions:

* ``act``         the model is trusted and this forecast clears the commit bar; ``side`` says
                  which quote to pull (``pull_ask`` when it expects up, ``pull_bid`` when down).
* ``hold``        trusted, but this forecast is not strong enough to act on. Quote as usual.
* ``stand_down``  the model has stopped working. Do not use its forecasts.

Three states sit behind those actions:

* ``healthy``     the raw model is trusted.
* ``stand_down``  a CUSUM on the model's nonconformity scores fired (its threshold is set for
                  a target average run length to a false alarm, on block-bootstrap replays, so
                  autocorrelation is counted). While here the model is still scored on every
                  matured label (a shadow check) and a fast adapter is tried.
* ``adapted``     the fast adapter is in use: a small remap of the model's own output
                  probabilities (multinomial logistic regression on the log-probabilities),
                  fitted on the labels that matured since the change. A full retrain needs
                  thousands of matured rows (minutes); the remap needs a few hundred. It is a
                  champion/challenger test: the remap is used only if it beats the raw model on
                  later rows it never saw. It can fix what is visible in the output
                  probabilities (a sign flip, a bias), not a model that has lost the signal
                  altogether; then the layer stays in stand-down. Its own monitor sends the
                  layer back to stand-down if it stops working, and the raw model is trusted
                  again as soon as its shadow error is back to the calibration level.

Prediction sets (ACI, so "90% of sets contain the truth" survives a stale calibration) and the
commit rule (act only on guesses that have been right often enough recently) are the same
pieces the rest of SureTick uses.

Labels arrive late (a forecast about one second ahead is only known one second later), so
``observe`` is called when a forecast's label matures, and the layer never uses a label earlier
than that. ``replay`` runs a recorded stream through it with that rule enforced.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

from .conformal import ACI, Calibrator, CommitControl, lac_scores, prediction_sets
from .monitors import CUSUM, calibrate_arl0, mean_uncertainty

ACT, HOLD, STAND_DOWN = "act", "hold", "stand_down"
HEALTHY, ADAPTED = "healthy", "adapted"  # states; "stand_down" is both a state and an action
PULL_ASK, PULL_BID = "pull_ask", "pull_bid"  # up forecast: sell side is stale; down forecast: buy side


@dataclass(frozen=True)
class TrustConfig:
    alpha: float = 0.10  # target miscoverage of the prediction sets (90% coverage)
    gamma: float = 0.005  # ACI step size
    arl0: float = 50_000  # average steps between false stand-downs (83 min at 100 ms)
    cusum_k: float = 1.0  # CUSUM allowance, in standard deviations of the score
    block: int = 100  # bootstrap block for the thresholds: keeps autocorrelation (10 s)
    mean_batch: int = 600  # batch length for the uncertainty of the baseline level
    recover_window: int = 900  # matured scores used to judge recovery of the raw model (90 s)
    recover_z: float = 1.0  # recovered when the window mean is within this many errors of baseline
    min_dwell: int = 300  # never trust the raw model again sooner than this after a stand-down
    pair_window: int = 300  # while remapped: rows over which raw and remapped scores are compared
    commit_target: float = 0.65  # accuracy the commit rule aims for
    commit_window: int = 3000  # matured forecasts the commit rule looks back over
    adapt: bool = True  # try the fast adapter during a stand-down
    adapt_min: int = 450  # matured rows since the change needed for a first try
    adapt_stride: int = 50  # then try again every this many matured rows
    adapt_max: int = 3000  # most rows used to fit the remap
    adapt_margin: float = 0.05  # the remap must lower the mean score by this much on unseen rows
    adapt_t: float = 3.0  # ... and by this many standard errors (on blocks of ``adapt_block``)
    adapt_block: int = 30
    horizon: int = 10  # label horizon in steps; fit and test rows are separated by this much
    up_class: int = 2
    down_class: int = 0
    max_pending: int = 100_000  # forecasts allowed to wait for a label before ``decide`` refuses
    n_sims: int = 200  # bootstrap replays that set the CUSUM threshold (a multiple of 20)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_sims < 20 or self.n_sims % 20:
            raise ValueError(f"n_sims must be a positive multiple of 20 (offset groups), got {self.n_sims}")


@dataclass(frozen=True)
class Decision:
    t: int  # forecast number; pass it back to ``observe`` when the label matures
    action: str  # "act", "hold" or "stand_down"
    side: str | None  # "pull_ask" / "pull_bid" when acting, else None
    prediction: int  # top class (after the remap, if the adapter is in use)
    confidence: float  # its probability
    prediction_set: tuple[int, ...]  # classes in the conformal set (all, or none, at the edges)
    committed: bool  # the commit rule would act on this forecast if the model were trusted
    state: str  # "healthy", "stand_down" or "adapted"
    reason: str  # one plain sentence


@dataclass
class _Pending:
    raw: np.ndarray
    raw_set: np.ndarray
    raw_committed: bool
    eff: np.ndarray | None = None  # remapped probabilities, when the adapter was in use
    remap_id: int = 0  # which remap made them
    eff_set: np.ndarray | None = None
    eff_committed: bool = False


class OutputRemap:
    """Multinomial logistic regression from log-probabilities to the true class. Small on
    purpose: three inputs, a few hundred rows, strong regularisation."""

    def __init__(self, n_classes: int, c: float = 1.0):
        self.n_classes, self.c = n_classes, c

    @staticmethod
    def _x(p: np.ndarray) -> np.ndarray:
        return np.log(np.clip(p, 1e-4, 1.0))

    def fit(self, probs: np.ndarray, y: np.ndarray) -> OutputRemap:
        if len(np.unique(y)) < 2:
            raise ValueError("the rows hold a single class")
        self.clf_ = LogisticRegression(C=self.c, max_iter=300).fit(self._x(probs), y)
        return self

    def __call__(self, probs: np.ndarray) -> np.ndarray:
        probs = np.atleast_2d(probs)
        out = np.zeros((len(probs), self.n_classes))
        out[:, self.clf_.classes_] = self.clf_.predict_proba(self._x(probs))
        return out


def _mode(scores: np.ndarray, probs: np.ndarray, y: np.ndarray, cfg: TrustConfig, rng, batch: int) -> dict:
    """Everything a trusted mode needs, built from out-of-sample ``probs``/``y``: the
    calibration scores, a warmed-up commit rule, ACI and a CUSUM whose threshold is set for
    ``cfg.arl0``. Used for the raw model (from the calibration set) and for the remap."""
    half = len(scores) // 2
    mean, std = float(scores.mean()), float(max(scores.std(), 1e-9))
    # The baseline level is an estimate from correlated rows: ~len/block independent pieces.
    mean_sd = float(
        np.hypot(
            mean_uncertainty([scores[:half], scores[half:]], batch),
            std / np.sqrt(max(len(scores) / cfg.block, 1.0)),
        )
    )
    threshold, _ = calibrate_arl0(
        CUSUM.vector_step(mean, std, cfg.cusum_k),
        np.zeros(cfg.n_sims),
        scores,
        cfg.arl0,
        np.linspace(0.5, 120, 240),
        cfg.block,
        cfg.n_sims,
        rng,
        mean_sd=mean_sd,
    )
    commit = CommitControl(target=cfg.commit_target, window=cfg.commit_window)
    for p, ok in zip(probs.max(axis=1), probs.argmax(axis=1) == y):  # warm start
        commit.update(float(p), bool(ok), False)
    commit.refresh()
    return {
        "calib": Calibrator(scores),
        "aci": ACI(cfg.alpha, cfg.gamma),
        "commit": commit,
        "cusum": CUSUM(mean, std, cfg.cusum_k, threshold),
        "mean": mean,
        "std": std,
        "mean_sd": mean_sd,
        "threshold": threshold,
    }


@dataclass
class TrustLayer:
    """See the module docstring. Build, ``calibrate``, then alternate ``decide`` / ``observe``."""

    cfg: TrustConfig = field(default_factory=TrustConfig)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.cfg.seed)
        self.events: list[dict] = []
        self.t = 0  # next forecast number
        self._pending: dict[int, _Pending] = {}
        self._calibrated = False

    # ------------------------------------------------------------------ set up
    def calibrate(self, probs: np.ndarray, y: np.ndarray) -> TrustLayer:
        """Learn what healthy looks like from out-of-sample forecasts of the model, with
        their true labels. The model must not have trained on these rows. At least ~1,000
        rows are advised; the layer refuses fewer than 200."""
        probs = _check_probs(probs)
        y = np.asarray(y, dtype=int)
        if len(probs) != len(y):
            raise ValueError("probs and y must have the same length")
        if len(y) < 200:
            raise ValueError("need at least 200 calibration rows to learn what healthy looks like")
        if (y < 0).any() or (y >= probs.shape[1]).any():
            raise ValueError("y must hold class numbers 0..K-1 (no unknown labels)")
        cfg = self.cfg
        self.n_classes = probs.shape[1]
        self.raw = _mode(lac_scores(probs, y), probs, y, cfg, self.rng, cfg.mean_batch)
        # Recovery bar: the window mean may exceed baseline by this much (autocorrelated
        # scores carry ~window/block independent pieces of information, plus the baseline's
        # own uncertainty).
        n_eff = max(cfg.recover_window / cfg.block, 1.0)
        self.recover_tol = cfg.recover_z * float(
            np.hypot(self.raw["std"] / np.sqrt(n_eff), self.raw["mean_sd"])
        )
        self.state = HEALTHY
        self.remap: OutputRemap | None = None
        self._remap_id = 0
        self.ad: dict | None = None  # the adapted mode's calibration, commit rule, ACI, CUSUM
        # Known limit: ``_next_try`` counts rows since the change but ``_hist`` is capped, so adapter
        # retries stop after ~adapt_max + 2*adapt_min matured rows of one stand-down.
        self._hist: deque = deque(maxlen=cfg.adapt_max + 2 * cfg.adapt_min)  # (t, raw probs, y)
        self._shadow: deque = deque(maxlen=cfg.recover_window)
        self._pair: deque = deque(maxlen=cfg.pair_window)  # raw score minus remapped score
        self._dwell = 0
        self._last_zero = 0  # forecast number where the running CUSUM last sat at zero
        self._change = 0  # estimated first forecast of the change (CUSUM's last zero)
        self._next_try = 0
        self._recent_cov: deque = deque(maxlen=1000)
        self._recent_score: deque = deque(maxlen=cfg.recover_window)
        self._pending.clear()
        self._calibrated = True
        return self

    def recalibrate(self, probs: np.ndarray, y: np.ndarray) -> TrustLayer:
        """The firm replaced or retrained its model: learn healthy again from fresh
        out-of-sample forecasts of the *new* model. Forecasts still waiting for labels are
        dropped, and so is any stand-down or remap."""
        keep_events, keep_t = self.events, self.t
        self.calibrate(probs, y)
        self.events, self.t = keep_events, keep_t
        self.events.append({"t": self.t, "type": "recalibrated"})
        return self

    # ----------------------------------------------------------------- per step
    def _in_use(self) -> dict:
        return self.ad if self.state == ADAPTED else self.raw

    def decide(self, probs: np.ndarray) -> Decision:
        """Decision for one new forecast. Uses only labels already passed to ``observe``."""
        if not self._calibrated:
            raise RuntimeError("call calibrate() first")
        p = _check_probs(np.asarray(probs, dtype=float)[None, :])[0]
        if len(p) != self.n_classes:
            raise ValueError(f"expected {self.n_classes} class probabilities, got {len(p)}")
        cfg = self.cfg
        if len(self._pending) >= cfg.max_pending:
            raise RuntimeError(
                f"{len(self._pending):,} forecasts are still waiting for labels; "
                "call observe() as outcomes mature"
            )
        raw = self.raw
        raw_set = prediction_sets(p[None], raw["calib"].q_hat(raw["aci"].alpha_t))[0]
        raw_committed = raw["commit"].commits(float(p.max()))
        pend = _Pending(p, raw_set, raw_committed)
        if self.state == ADAPTED:
            eff = self.remap(p)[0]
            pend.eff, pend.remap_id = eff, self._remap_id
            pend.eff_set = prediction_sets(eff[None], self.ad["calib"].q_hat(self.ad["aci"].alpha_t))[0]
            pend.eff_committed = self.ad["commit"].commits(float(eff.max()))
            q, in_set, committed = eff, pend.eff_set, pend.eff_committed
        else:
            q, in_set, committed = p, raw_set, raw_committed
        t = self.t
        self.t += 1
        self._pending[t] = pend

        pred, conf = int(q.argmax()), float(q.max())
        if self.state == "stand_down":
            action, side = STAND_DOWN, None
            reason = "The model stopped matching the market; its forecasts are paused until it recovers."
        elif committed and pred in (cfg.up_class, cfg.down_class):
            action = ACT
            side = PULL_ASK if pred == cfg.up_class else PULL_BID
            reason = (
                "The model is trusted and this guess has been reliable lately."
                if self.state == HEALTHY
                else "The model was remapped to the new market and this guess has been reliable lately."
            )
        else:
            action, side = HOLD, None
            reason = (
                "The model is trusted, but this guess is not strong enough to act on."
                if not committed
                else "The model is trusted and expects no move."
            )
        return Decision(
            t, action, side, pred, conf, tuple(int(c) for c in np.flatnonzero(in_set)), committed,
            self.state, reason,
        )  # fmt: skip

    def observe(self, t: int, y: int) -> None:
        """Feed the true class of forecast ``t`` once it is known. Labels must come in
        forecast order (they do for a fixed horizon). Never call it earlier than that."""
        if t not in self._pending:
            raise KeyError(f"forecast {t} is not waiting for a label (already observed, or never made)")
        if t != min(self._pending):
            raise ValueError(f"labels must arrive in order: forecast {min(self._pending)} is still waiting")
        if not 0 <= y < self.n_classes:
            raise ValueError(f"label must be 0..{self.n_classes - 1}, got {y}")
        cfg, raw = self.cfg, self.raw
        f = self._pending.pop(t)
        score = float(1.0 - f.raw[y])
        # The raw model is always scored: its sets, its commit rule, its history.
        raw["aci"].update(not f.raw_set[y])
        raw["commit"].update(float(f.raw.max()), bool(f.raw.argmax() == y), f.raw_committed)
        self._hist.append((t, f.raw, y))
        eff = f.eff if f.eff is not None and f.remap_id == self._remap_id and self.ad is not None else None
        if eff is not None:  # (a forecast from an older remap, or from before one, is not scored by this one)
            self.ad["aci"].update(not f.eff_set[y])
            self.ad["commit"].update(float(eff.max()), bool(eff.argmax() == y), f.eff_committed)
        shown = eff if eff is not None else f.raw
        self._recent_cov.append(bool((f.eff_set if eff is not None else f.raw_set)[y]))
        self._recent_score.append(float(1.0 - shown[y]))

        if self.state == HEALTHY:
            self._step_cusum(raw["cusum"], score, t)
        elif self.state == ADAPTED:
            self._dwell += 1
            if eff is not None:
                self._pair.append(score - float(1.0 - eff[y]))
            if self._raw_better():
                self._to_healthy(t)
            elif eff is not None:
                self._step_cusum(self.ad["cusum"], float(1.0 - eff[y]), t)
        else:  # stand_down: shadow check, and try the adapter
            self._dwell += 1
            self._shadow.append(score)
            if self._raw_recovered():
                self._to_healthy(t)
            elif cfg.adapt:
                self._try_adapt(t)

    # ------------------------------------------------------------- transitions
    def _step_cusum(self, cusum: CUSUM, score: float, t: int) -> None:
        if cusum.S == 0.0:
            self._last_zero = t
        if cusum.update(score):
            self._change = self._last_zero
            self.state, self._dwell = "stand_down", 0
            self._shadow.clear()
            self._next_try = 0
            self.events.append({"t": self.t, "forecast": t, "type": "stand_down", "change": self._change})

    def _raw_recovered(self) -> bool:
        return bool(
            self._dwell >= self.cfg.min_dwell
            and len(self._shadow) == self._shadow.maxlen
            and float(np.mean(self._shadow)) <= self.raw["mean"] + self.recover_tol
        )

    def _raw_better(self) -> bool:
        """While remapped: has the raw model overtaken the remap (the market went back to
        what the model knows)? Both are scored on the same rows, so the comparison is paired:
        far less noisy than judging the raw model's level alone."""
        cfg = self.cfg
        if self._dwell < cfg.min_dwell or len(self._pair) < self._pair.maxlen:
            return False
        d = np.asarray(self._pair)
        n_b = len(d) // cfg.adapt_block
        blocks = d[: n_b * cfg.adapt_block].reshape(n_b, cfg.adapt_block).mean(axis=1)
        se = float(blocks.std(ddof=1) / np.sqrt(n_b))
        mean = float(blocks.mean())  # > 0: the remap is better
        return mean <= -cfg.adapt_margin and -mean >= cfg.adapt_t * max(se, 1e-12)

    def _to_healthy(self, t: int) -> None:
        self.state = HEALTHY
        self.remap, self.ad = None, None
        self.raw["cusum"].S = 0.0
        self._last_zero = t
        self.events.append({"t": self.t, "forecast": t, "type": "recovered"})

    def _try_adapt(self, t: int) -> None:
        """Fit a candidate remap on the rows since the estimated change; adopt it only if it
        clearly beats the raw model on later rows it did not see."""
        cfg = self.cfg
        rows = [r for r in self._hist if r[0] >= self._change]
        if len(rows) < cfg.adapt_min or len(rows) < self._next_try:
            return
        self._next_try = len(rows) + cfg.adapt_stride
        rows = rows[-cfg.adapt_max :]
        probs = np.array([r[1] for r in rows])
        y = np.array([r[2] for r in rows])
        cut = int(0.7 * len(rows))
        fit_end, test_start = cut, cut + cfg.horizon  # purge: labels overlap for `horizon` steps
        try:
            cand = OutputRemap(self.n_classes).fit(probs[:fit_end], y[:fit_end])
        except ValueError:
            return
        old = lac_scores(probs[test_start:], y[test_start:])
        new_p = cand(probs[test_start:])
        new = lac_scores(new_p, y[test_start:])
        gain = old - new  # > 0: the remap fits better
        n_b = len(gain) // cfg.adapt_block
        if n_b < 4:
            return
        blocks = gain[: n_b * cfg.adapt_block].reshape(n_b, cfg.adapt_block).mean(axis=1)
        se = float(blocks.std(ddof=1) / np.sqrt(n_b))
        mean_gain = float(blocks.mean())
        if mean_gain < cfg.adapt_margin or mean_gain < cfg.adapt_t * max(se, 1e-12):
            return
        # Adopt: the deployed remap uses every row since the change; its prediction sets,
        # commit rule and monitor start from the unseen rows scored above.
        self.remap = OutputRemap(self.n_classes).fit(probs, y)
        self._remap_id += 1
        self.ad = _mode(new, new_p, y[test_start:], cfg, self.rng, max(len(new) // 4, 10))
        self.state, self._dwell = ADAPTED, 0
        self._shadow.clear()
        self._pair.clear()
        self._last_zero = t
        self.events.append(
            {"t": self.t, "forecast": t, "type": "adapted", "gain": mean_gain, "rows": len(rows)}
        )

    # ------------------------------------------------------------------ reading
    def _stress(self, m: dict) -> float:
        """CUSUM / threshold, held at 1 for the whole stand-down (the CUSUM itself resets on alarm)."""
        s = float(m["cusum"].S / m["threshold"])
        return max(s, 1.0) if self.state == "stand_down" else s

    def health(self) -> dict:
        """A plain snapshot for a dashboard."""
        if not self._calibrated:
            raise RuntimeError("call calibrate() first")
        m = self._in_use()
        return {
            "state": self.state,
            "stress": self._stress(m),  # 0 calm .. 1 = stand down
            "recent_error": float(np.mean(self._recent_score)) if self._recent_score else float("nan"),
            "baseline_error": m["mean"],
            "coverage": float(np.mean(self._recent_cov)) if self._recent_cov else float("nan"),
            "alpha_t": float(m["aci"].alpha_t),
            "commit_threshold": float(m["commit"].lam),
            "stand_downs": sum(e["type"] == "stand_down" for e in self.events),
            "adaptations": sum(e["type"] == "adapted" for e in self.events),
            "waiting_for_labels": len(self._pending),
        }


def _check_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("probs must be an array of shape (n, K) with K >= 2")
    if not np.isfinite(p).all():
        raise ValueError("probs contain NaN or infinity")
    if (p < -1e-9).any() or (p > 1 + 1e-9).any() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("each row of probs must be probabilities that sum to 1")
    return np.clip(p, 0.0, 1.0)


@dataclass
class TrustTrace:
    """Result of ``replay``: arrays aligned with the rows [start, end) of the stream."""

    start: int
    end: int
    action: np.ndarray  # object array of "act" / "hold" / "stand_down"
    state: np.ndarray  # object array of "healthy" / "stand_down" / "adapted"
    side: np.ndarray  # +1 pull_ask (up), -1 pull_bid (down), 0 none
    committed: np.ndarray  # the commit rule alone, ignoring health
    stress: np.ndarray  # CUSUM / threshold at each step, 0..1+
    events: list[dict]

    @property
    def acting(self) -> np.ndarray:
        return self.action == ACT

    @property
    def standing_down(self) -> np.ndarray:
        return self.action == STAND_DOWN


def replay(layer: TrustLayer, probs: np.ndarray, y: np.ndarray, start: int, end: int, h: int) -> TrustTrace:
    """Run rows [start, end) through ``layer`` with the maturity rule enforced: the decision
    at row t sees only labels of forecasts made at or before t - h. Rows whose label is
    unknown (y < 0) are decided on but never observed."""
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y)
    n = end - start
    action = np.empty(n, dtype=object)
    state = np.empty(n, dtype=object)
    side = np.zeros(n, dtype=int)
    committed = np.zeros(n, dtype=bool)
    stress = np.zeros(n)
    made: dict[int, int] = {}  # row -> forecast number
    for i, t in enumerate(range(start, end)):
        tp = t - h
        if tp >= start:
            if y[tp] >= 0:
                layer.observe(made[tp], int(y[tp]))
            else:  # unknown label: drop the pending forecast
                layer._pending.pop(made[tp], None)
        d = layer.decide(probs[t])
        made[t] = d.t
        action[i], state[i] = d.action, d.state
        side[i] = {PULL_ASK: 1, PULL_BID: -1}.get(d.side, 0)
        committed[i] = d.committed
        m = layer._in_use()
        stress[i] = layer._stress(m)
    return TrustTrace(start, end, action, state, side, committed, stress, list(layer.events))
