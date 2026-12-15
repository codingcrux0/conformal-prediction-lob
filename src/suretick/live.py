"""Live mode: forecast a real exchange order book as it streams, with the whole system on.

Every 100 ms ``LiveEngine.step`` takes the latest snapshot and, following the same rules as
the replay engine in ``stream.py`` (policy ``regime_bank``):

1. the label that just matured (the forecast made 1 s ago) updates ACI, the CUSUM error
   monitor and the running scores;
2. a finished refit is applied, or a due one is started (in a background thread, so the
   100 ms loop never waits for training);
3. every second, stored models are compared on the last 30 s (regime memory) and the KS
   input monitor runs; an input alarm reweights the calibration data;
4. the current model predicts, the conformal layer issues an answer set, and the commit
   layer decides whether to act on the top guess (or say "not sure").

Markets with a shipped model (``live_models/<symbol>.json.gz``, trained on recorded Binance
books) forecast from the first seconds. Other markets are learned from the stream first
(about 14 minutes). ``LiveRunner`` connects to Binance's public market-data stream (no
account, no key) and feeds the engine.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import ssl
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .conformal import ACI, Calibrator, CommitControl, DensityRatio, lac_scores
from .features import theta_balanced, to_class
from .models import (
    LightGBM,
    Majority,
    RowPredictor,
    _full_proba,
    lightgbm_ready,
    load_lightgbm,
    make_model,
    out_of_fold_proba,
)
from .monitors import CUSUM, KSMonitor, calibrate_arl0, mean_uncertainty
from .online import OnlineFeatures
from .ops import AuditLog, Webhook
from .stream import StreamConfig, bank_pick
from .treemodel import TextBooster

MODEL_DIR = Path(__file__).parent / "live_models"
FEED_URL = "wss://data-stream.binance.vision/stream?streams={symbol}@depth20@100ms"
# The same public feed on other addresses: when a network or firewall blocks one, the next is tried.
FEED_FALLBACKS = (
    "wss://stream.binance.com:9443/stream?streams={symbol}@depth20@100ms",
    "wss://stream.binance.com:443/stream?streams={symbol}@depth20@100ms",
)
LEVELS = 5
DEFAULT_CALL_TARGET = 0.75  # accuracy the directional-call rule aims for (flat outcomes count as misses)
STEP_SECONDS = 0.1
SYMBOLS = ("btcusdt", "ethusdt", "solusdt", "bnbusdt", "xrpusdt", "dogeusdt")
CLASS_NAMES = ("down", "flat", "up")
WARM_RETRY_STEPS = round(60 / STEP_SECONDS)  # wait a minute before training the first model again
WARN_SECONDS = 120.0  # how long a market-change notice stays up after the event that set it off
# event type -> (level, headline, what it means for the person watching)
WARNINGS = {
    "alarm_perf": (
        "alert",
        "Warning: the model is getting worse, so the market has probably changed",
        "Its recent mistakes are above the alarm level. SureTick is retraining on the latest minutes. "
        "Treat the forecasts with extra care until it recovers.",
    ),
    "alarm_feature": (
        "watch",
        "Heads up: the order book looks different from what the model was trained on",
        "The live book no longer looks like the training data. No drop in the model's accuracy has been "
        "detected, and the calibration data was reweighted so the 90% promise still holds.",
    ),
    "refit_new": (
        "ok",
        "Adapted: a new model is in use",
        "SureTick retrained after the change and adopted the better model.",
    ),
    "switch": (
        "ok",
        "Adapted: switched back to a stored model",
        "The market looks like one it has seen before, so the matching model is back in use.",
    ),
    "refit_old": (
        "ok",
        "Checked: the current model is still the best",
        "SureTick retrained, but the model it already had did better, so it kept it.",
    ),
}


# ------------------------------------------------------------------ models on disk


def live_model(cfg: StreamConfig, seed: int = 0):
    """The forecaster live mode trains. For LightGBM, 40 trees at a faster learning rate score the
    same as the replay's 200 (checked on a day of recorded Bitcoin, from 20 minutes to 2 hours of
    training) and answer in about a third of the time."""
    if cfg.model == "lightgbm":
        return LightGBM(seed=seed, n_estimators=40, learning_rate=0.15)
    return make_model(cfg.model, seed=seed)


class SavedModel:
    """A forecaster loaded from a saved live model (LightGBM text format, no pickle)."""

    def __init__(self, d: dict):
        self.kind = d["kind"]
        if self.kind == "majority":
            self.freq = np.asarray(d["freq"], dtype=float)
        else:
            self.classes = np.asarray(d["classes"], dtype=int)
            if lightgbm_ready():
                self.booster = load_lightgbm().Booster(model_str=d["booster"])
                self._row = RowPredictor(self.booster)
            else:  # no OpenMP library (a Mac without libomp): read the model's text ourselves
                self.booster = TextBooster(d["booster"])
                self._row = self.booster.predict_row

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "majority":
            return np.tile(self.freq, (len(X), 1))
        return _full_proba(self.booster.predict(np.asarray(X, dtype=float)).reshape(len(X), -1), self.classes)

    def predict_row(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "majority":
            return self.freq.copy()
        return _full_proba(self._row(x)[None], self.classes)[0]


def model_to_dict(model) -> dict:
    inner = model.model_
    if isinstance(inner, Majority):
        return {"kind": "majority", "freq": inner.freq_.tolist()}
    return {
        "kind": "lightgbm",
        "classes": inner.classes_.tolist(),
        "booster": inner.booster_.model_to_string(),
    }


def fit_head(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    cfg: StreamConfig,
    seed: int = 0,
    model=None,
    ks_on_cal_only: bool = False,
) -> dict:
    """Train (or adopt ``model``), calibrate, and build the monitors exactly as the replay
    engine does: CUSUM standardised and thresholded on the out-of-fold error history,
    KS on the train + calibration features (or the calibration rows only, to keep saved
    models small)."""
    rng = np.random.default_rng(seed)
    model = model or live_model(cfg, seed).fit(X_train, y_train)
    cal_scores = lac_scores(model.predict_proba(X_cal), y_cal)
    oof = out_of_fold_proba(
        lambda: live_model(cfg, seed), X_train, y_train, cfg.oof_folds, cfg.embargo
    )
    oof_scores = lac_scores(oof, y_train)
    hist = np.r_[oof_scores, cal_scores]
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
        mean_sd=mean_uncertainty([oof_scores, cal_scores], cfg.mean_batch),
    )
    ref = X_cal if ks_on_cal_only else np.vstack([X_train, X_cal])
    ks = KSMonitor(ref, cfg.window, cfg.ks_alpha, cfg.n_perm, cfg.ks_persist, rng)
    return {
        "model": model,
        "cal_X": X_cal,
        "cal_scores": cal_scores,
        "cusum": (mu, sd, H),
        "ks_ref": ref,
        "ks_threshold": ks.threshold,
    }


def build_live_model(book, symbol: str, cfg: StreamConfig, n_train: int, n_cal: int, seed: int = 0) -> dict:
    """Train a shippable live model on a recorded book (a ``load_book`` frame)."""
    from .experiment import prepare
    from .features import infer_tick

    P = prepare(book, cfg, n_train, n_cal, step_seconds=STEP_SECONDS, theta_rule="balanced")
    head = fit_head(P.X[P.train], P.y[P.train], P.X[P.cal], P.y[P.cal], cfg, seed, ks_on_cal_only=True)
    times = book["time"] if "time" in book else None
    r = lambda a: np.asarray(a, dtype=float).round(6).tolist()  # noqa: E731
    return {
        "version": 1,
        "symbol": symbol,
        "tick": infer_tick(book),
        "theta": P.theta,
        "h": cfg.h,
        "levels": LEVELS,
        "feature_names": P.feature_names,
        "trained_from": str(times.iloc[P.train.start]) if times is not None else None,
        "trained_to": str(times.iloc[P.cal.stop - 1]) if times is not None else None,
        "model": model_to_dict(head["model"]),
        "cal_X": r(head["cal_X"]),
        "cal_scores": r(head["cal_scores"]),
        "cusum": list(head["cusum"]),
        "ks_threshold": head["ks_threshold"],
    }


def save_live_model(art: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")  # write beside the target, then swap: no half-written file
    try:
        with gzip.open(tmp, "wt", compresslevel=9) as f:
            json.dump(art, f, separators=(",", ":"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_live_model(symbol: str, model_dir: Path = MODEL_DIR) -> dict | None:
    path = model_dir / f"{symbol}.json.gz"
    if not path.is_file():
        return None
    with gzip.open(path, "rt") as f:
        return json.load(f)


# ------------------------------------------------------------------------ engine


def _refit_job(X_tr, y_tr, X_cal, y_cal, current, cfg, seed) -> dict:
    """Champion vs challenger on the newest matured window (runs off the hot path)."""
    challenger = live_model(cfg, seed).fit(X_tr, y_tr)
    new_score = float(lac_scores(challenger.predict_proba(X_cal), y_cal).mean())
    old_scores = lac_scores(current.predict_proba(X_cal), y_cal)
    if new_score < float(old_scores.mean()):
        return {"kept": "new", "head": fit_head(X_tr, y_tr, X_cal, y_cal, cfg, seed, model=challenger)}
    return {"kept": "old", "cal_X": X_cal, "cal_scores": old_scores}


class LiveEngine:
    """The full system on a stream of snapshots, one ``step`` per 100 ms."""

    def __init__(
        self,
        tick: float,
        theta: float | None = None,
        cfg: StreamConfig | None = None,
        levels: int = LEVELS,
        seed: int = 0,
        capacity: int = 72_000,
        background: bool = True,
        warmup: tuple[int, int] = (5800, 1990),
        call_target: float = DEFAULT_CALL_TARGET,
    ):
        self.cfg = cfg or StreamConfig()
        self.tick, self.theta, self.seed = tick, theta, seed
        self.warmup = warmup
        self.feats = OnlineFeatures(levels, self.cfg.h, tick)
        self.C = capacity
        F = levels + 6
        self.X = np.full((capacity, F), np.nan)
        self.mid = np.full(capacity, np.nan)
        self.half_spread = np.full(capacity, np.nan)
        self.move = np.full(capacity, np.nan)
        self.y = np.full(capacity, -1, dtype=np.int64)
        self.probs = np.full((capacity, 3), np.nan)
        self.sets = np.zeros((capacity, 3), dtype=bool)
        self.abstain = np.zeros(capacity, dtype=bool)
        self.called = np.zeros(capacity, dtype=bool)  # a directional call was made on this forecast
        self.predicted = np.zeros(capacity, dtype=bool)
        self.base = self.t = 0
        self.first_valid: int | None = None
        self.heads: list[dict] = []
        self.head: dict | None = None
        self.calib: Calibrator | None = None
        self.cal_X = self.cal_scores = None
        self.dr: DensityRatio | None = None
        self.ess_ok = True
        self.aci = ACI(self.cfg.alpha, self.cfg.gamma)
        self.cusum: CUSUM | None = None
        self.ks: KSMonitor | None = None
        self.pending: dict | None = None
        self.warm_retry_at = 0  # after a failed first training, no new attempt before this step
        self._told_no_trainer = False  # said once that training is off (no OpenMP library)
        self.job: tuple[Future, dict] | None = None
        self.pool = ThreadPoolExecutor(max_workers=1) if background else None
        self.last_switch = self.last_perf_alarm = -(10**9)
        self.commit_ctl = CommitControl()
        # Directional calls: up or down, made only when the model is very sure (README, "Calls").
        self.call_target = call_target
        self.call_ctl = CommitControl(target=call_target)
        self.n_calls = self.n_calls_ok = self.n_calls_moved = self.n_calls_moved_ok = 0
        self.cov_by_class = np.zeros((3, 2), dtype=int)  # per true class: covered, total
        self.sinks: list = []  # callables (kind, record) told about every event and chart point
        self.events: deque[dict] = deque(maxlen=200)
        self.current: dict | None = None
        # running scores over every matured forecast, and over the last minute
        self.n = self.n_cov = self.n_correct = self.n_abst = self.n_commit = self.n_commit_ok = 0
        self.n_moved = self.n_moved_ok = 0  # forecasts where the price really moved, and up-vs-down was right
        self.value = 0.0
        self.last_call: dict | None = None  # the forecast whose outcome arrived most recently
        self.recent: deque[tuple[bool, bool, bool]] = deque(maxlen=round(60 / STEP_SECONDS))
        self.series: deque[dict] = deque(maxlen=3600)
        self.series_count = 0
        # detail for the statistics panels: what happened vs the top guess, answer-set sizes, speed
        self.confusion = np.zeros((3, 3), dtype=int)
        self.set_sizes = np.zeros(4, dtype=int)
        self.recent_size: deque[int] = deque(maxlen=round(60 / STEP_SECONDS))
        self.counts: dict[str, int] = {}
        self.lat: deque[float] = deque(maxlen=5000)  # seconds spent per snapshot (everything, monitors too)
        self.fc_lat: deque[float] = deque(maxlen=5000)  # seconds from snapshot to forecast
        self.book = None
        self.imbalance = 0.0
        self._activity = 0.0  # order-book activity since the last chart point (not traded volume)
        self.ks_stat = self.ks_limit = None

    @classmethod
    def from_saved(cls, art: dict, **kw) -> LiveEngine:
        cfg = replace(StreamConfig(), h=art["h"])
        eng = cls(art["tick"], art["theta"], cfg, levels=art["levels"], **kw)
        cal_X = np.asarray(art["cal_X"], dtype=float)
        head = {
            "model": SavedModel(art["model"]),
            "cal_X": cal_X,
            "cal_scores": np.asarray(art["cal_scores"], dtype=float),
            "cusum": tuple(art["cusum"]),
            "ks_ref": cal_X,
            "ks_threshold": art["ks_threshold"],
        }
        try:
            d = datetime.fromisoformat(art["trained_to"])
            trained = f"{d.day} {d:%b %Y}"
        except (KeyError, TypeError, ValueError):
            trained = None
        eng._adopt(head, 0, f"Shipped model (trained {trained})" if trained else "Shipped model")
        eng.events.clear()
        return eng

    # ---------------------------------------------------------------- indexing
    def _i(self, t: int) -> int:
        return t - self.base

    def _rows(self, a: int, b: int) -> slice:
        if a < self.base:
            raise IndexError("window is older than the buffer")
        return slice(a - self.base, b - self.base)

    def _compact(self) -> None:
        keep = self.C // 2
        drop = self.C - keep
        fill = {"y": -1, "sets": False, "abstain": False, "called": False, "predicted": False}
        names = ("X", "mid", "half_spread", "move", "y", "probs", "sets", "abstain", "called", "predicted")
        for name in names:
            arr = getattr(self, name)
            arr[:keep] = arr[drop:]
            arr[keep:] = fill.get(name, np.nan)
        self.base += drop

    def _event(self, t: int, kind: str, text: str, **extra) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + 1
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        rec = {"s": round(t * STEP_SECONDS, 1), "utc": stamp, "type": kind, "text": text, **extra}
        self.events.append(rec)
        self._tell("event", rec)

    def _tell(self, kind: str, record: dict) -> None:
        """Hand a record to the log and alert sinks. A sink that fails is dropped, never the stream."""
        for sink in list(self.sinks):
            try:
                sink(kind, record)
            except Exception:  # noqa: BLE001 - one broken sink must not stop the stream
                self.sinks.remove(sink)

    # -------------------------------------------------------------------- step
    def step(self, bid_px, bid_sz, ask_px, ask_sz) -> None:
        cfg = self.cfg
        t0 = time.perf_counter()
        if self.t - self.base >= self.C:
            self._compact()
        t, i = self.t, self._i(self.t)
        x = self.feats.update(bid_px, bid_sz, ask_px, ask_sz)
        self._activity += self.feats.flow
        t_feat = time.perf_counter() - t0
        self.X[i] = x
        self.mid[i] = (float(bid_px[0]) + float(ask_px[0])) / 2
        self.half_spread[i] = (float(ask_px[0]) - float(bid_px[0])) / self.tick / 2
        self.book = (bid_px, bid_sz, ask_px, ask_sz)
        b, a = float(np.sum(bid_sz)), float(np.sum(ask_sz))
        self.imbalance = (b - a) / (b + a) if b + a > 0 else 0.0
        if self.first_valid is None and np.isfinite(x).all():
            self.first_valid = t
        if t - cfg.h >= self.base:  # 1. the label of the forecast made h steps ago
            j = i - cfg.h
            self.move[j] = (self.mid[i] - self.mid[j]) / self.tick
            if self.theta is not None:
                self.y[j] = to_class(self.move[j : j + 1], self.theta)[0]
                if self.predicted[j]:
                    self._matured(t - cfg.h)
        self._poll_job(t)  # 2. reactions
        if self.pending and t >= self.pending["due"] and self.job is None:
            self._start_pending(t)
        if self.head is None:
            self._maybe_warm_up(t)
        elif t % cfg.mon_stride == 0:  # 3. regime memory (every 30 s), then the input monitor
            if t % cfg.bank_window == 0:
                self._maybe_switch(t)
            self._check_ks(t)
        if self.head is not None and np.isfinite(x).all():  # 4. forecast
            t1 = time.perf_counter()
            self._predict(t, x)
            self.fc_lat.append(t_feat + time.perf_counter() - t1)
        if t % round(1 / STEP_SECONDS) == 0:
            self._record_point(t)
        self.lat.append(time.perf_counter() - t0)
        self.t += 1

    def _predict(self, t: int, x: np.ndarray) -> None:
        i = self._i(t)
        model = self.head["model"]
        p = model.predict_row(x) if hasattr(model, "predict_row") else model.predict_proba(x[None])[0]
        w = 1.0 if self.dr is None else self.dr.row(x)
        s = (1.0 - p) <= self.calib.q_hat(self.aci.alpha_t, w)
        self.probs[i], self.sets[i], self.predicted[i] = p, s, True
        # The set keeps the coverage promise; the commit layer decides whether to act.
        self.abstain[i] = not self.commit_ctl.commits(float(p.max())) or not self.ess_ok
        self.called[i] = self.call_ctl.commits(float(max(p[0], p[2]))) and self.ess_ok
        self.current = {
            "probs": p.round(4).tolist(),
            "set": [CLASS_NAMES[c] for c in np.flatnonzero(s)],
            "abstain": bool(self.abstain[i]),
            "guess": CLASS_NAMES[int(p.argmax())],
            "call": (("down", "up")[int(p[2] > p[0])] if self.called[i] else None),
        }

    def _matured(self, tp: int) -> None:
        j = self._i(tp)
        y, s, p = self.y[j], self.sets[j], self.probs[j]
        covered, correct, abst = bool(s[y]), bool(p.argmax() == y), bool(self.abstain[j])
        self.aci.update(not covered)
        self.commit_ctl.update(float(p.max()), correct, not abst)
        way = 2 if p[2] > p[0] else 0  # the up-or-down side the model leans to, whatever the top guess is
        called, right = bool(self.called[j]), way == y  # a call that ends flat counts as a miss
        self.call_ctl.update(float(max(p[0], p[2])), right, called)
        if called:
            self.n_calls += 1
            self.n_calls_ok += right
            if y != 1:
                self.n_calls_moved += 1
                self.n_calls_moved_ok += right
        self.cov_by_class[int(y)] += (int(covered), 1)
        if self.cusum and self.cusum.update(1.0 - p[y]):
            self.last_perf_alarm = self.t
            busy = self.job is not None or (self.pending and self.pending["kind"] == "cusum")
            if not busy:  # one log line per episode; repeats while a refit is on its way are counted
                self._event(self.t, "alarm_perf", "Error monitor alarm: the model got worse")
            self._trigger(self.t, "cusum", "refit")
        guess, mv, hs = int(p.argmax()), self.move[j], self.half_spread[j]
        self.last_call = {
            "fs": round(tp * STEP_SECONDS, 1),
            "fcall": guess - 1,
            "fhit": int(correct),
            "fsure": int(not abst),  # the same rule as the "Not sure" on the forecast card
        }
        self.value += 0.0 if abst else (mv - hs) if guess == 2 else (-mv - hs) if guess == 0 else 0.0
        self.n += 1
        self.n_cov += covered
        self.n_correct += correct
        self.n_abst += abst
        if not abst:
            self.n_commit += 1
            self.n_commit_ok += correct
        if y != 1:  # the price moved: was the up-or-down call right (flat set aside)?
            self.n_moved += 1
            self.n_moved_ok += (p[2] > p[0]) == (y == 2)
        self.recent.append((covered, correct, abst))
        self.confusion[int(y), int(p.argmax())] += 1
        self.set_sizes[int(s.sum())] += 1
        self.recent_size.append(int(s.sum()))

    # --------------------------------------------------------------- reactions
    def _trigger(self, t: int, kind: str, action: str) -> None:
        if self.pending and not (action == "refit" and self.pending["action"] == "recal"):
            return
        delay = self.cfg.refit_delay if action == "refit" else self.cfg.r_cal + self.cfg.h
        self.pending = {"trigger": t, "due": t + delay, "kind": kind, "action": action}

    def _submit(self, fn, *args, meta: dict) -> None:
        if self.pool is None:  # tests: run inline
            fut: Future = Future()
            try:
                fut.set_result(fn(*args))
            except Exception as e:  # noqa: BLE001 - surfaced as an event below
                fut.set_exception(e)
        else:
            fut = self.pool.submit(fn, *args)
        self.job = (fut, meta)

    def _can_train(self, t: int, what: str) -> bool:
        """Training needs LightGBM's OpenMP library. Without it (a Mac without `brew install libomp`),
        say so once and carry on with the model we have, instead of failing every time."""
        if lightgbm_ready():
            return True
        if not self._told_no_trainer:
            self._told_no_trainer = True
            self._event(
                t,
                "note",
                f"{what} is off: LightGBM's OpenMP library is missing on this computer. The model keeps "
                "forecasting. On a Mac, run `brew install libomp` and restart the app to turn it on.",
            )
        return False

    def _start_pending(self, t: int) -> None:
        job, cfg = self.pending, self.cfg
        self.pending = None
        if job["action"] == "recal":
            self._recalibrate(t)
            self._event(t, "recal", "Refreshed the calibration data")
            return
        if not self._can_train(t, "Retraining"):
            return
        cal = (t - cfg.h - cfg.r_cal, t - cfg.h)
        train = (cal[0] - cfg.embargo - cfg.r_fit, cal[0] - cfg.embargo)
        tr, ca = self._rows(*train), self._rows(*cal)
        X_tr, y_tr, X_cal, y_cal = self.X[tr].copy(), self.y[tr].copy(), self.X[ca].copy(), self.y[ca].copy()
        if not (np.isfinite(X_tr).all() and (y_tr >= 0).all() and (y_cal >= 0).all()):
            return
        self._event(t, "refit_start", "Retraining on the last 4 minutes")
        self._submit(
            _refit_job,
            X_tr,
            y_tr,
            X_cal,
            y_cal,
            self.head["model"],
            cfg,
            self.seed,
            meta={"kind": "refit", **job},
        )

    def _poll_job(self, t: int) -> None:
        if self.job is None or not self.job[0].done():
            return
        fut, meta = self.job
        self.job = None
        if fut.exception():
            self._event(t, "error", f"Training failed: {fut.exception()}")
            if meta["kind"] == "warmup":
                self.warm_retry_at = t + WARM_RETRY_STEPS
            return
        res = fut.result()
        if meta["kind"] == "warmup":
            self._adopt(res, t, "Learned from this stream")
            return
        if res["kept"] == "new":
            self._adopt(res["head"], t, f"Retrained at {datetime.now(timezone.utc):%H:%M} UTC")
            self._event(t, "refit_new", "Retrained and adopted the new model")
            return
        self._set_calibration(res["cal_X"], res["cal_scores"])
        self.aci.reset()
        self._event(t, "refit_old", "Retrained, but the old model was still better")
        if self.last_perf_alarm > meta["trigger"]:  # the alarm kept firing: try again on fresher data
            trig = self.last_perf_alarm
            self.pending = {
                "trigger": trig,
                "due": trig + self.cfg.refit_delay,
                "kind": "cusum",
                "action": "refit",
            }

    def _maybe_warm_up(self, t: int) -> None:
        if self.first_valid is None or self.job is not None or t < self.warm_retry_at:
            return
        cfg, (n_train, n_cal) = self.cfg, self.warmup
        train = (self.first_valid, self.first_valid + n_train)
        cal = (train[1] + cfg.embargo, train[1] + cfg.embargo + n_cal)
        if t < cal[1] + cfg.h or train[0] < self.base:  # not ready, or compaction moved past the window
            return
        if self.theta is None:  # the label definition is fixed once, from the training moves
            self.theta = theta_balanced(self.move[self._rows(*train)])
            known = np.isfinite(self.move)
            self.y[known] = to_class(self.move[known], self.theta)
        if not self._can_train(t, "Training the first model"):
            self.warm_retry_at = t + WARM_RETRY_STEPS
            return
        tr, ca = self._rows(*train), self._rows(*cal)
        self._event(t, "refit_start", "Training the first model on this stream")
        self._submit(
            fit_head,
            self.X[tr].copy(),
            self.y[tr].copy(),
            self.X[ca].copy(),
            self.y[ca].copy(),
            cfg,
            self.seed,
            meta={"kind": "warmup"},
        )

    def warmup_progress(self) -> float:
        if self.head is not None:
            return 1.0
        if self.first_valid is None:
            return 0.0
        need = sum(self.warmup) + self.cfg.embargo + self.cfg.h
        return min((self.t - self.first_valid) / need, 0.99)

    def _adopt(self, head: dict, t: int, name: str) -> None:
        cfg = self.cfg
        head = {**head, "name": name, "born": t}
        self.heads.append(head)
        if len(self.heads) > cfg.bank_max:  # forget the oldest stored model (never the new one)
            self.heads.pop(0)
        self.head = head
        self._set_calibration(head["cal_X"], head["cal_scores"])
        mu, sd, H = head["cusum"]
        self.cusum = CUSUM(mu, sd, cfg.cusum_k, H)
        self.ks = KSMonitor.from_threshold(head["ks_ref"], cfg.window, head["ks_threshold"], cfg.ks_persist)
        self.aci.reset()

    def _set_calibration(self, cal_X: np.ndarray, cal_scores: np.ndarray) -> None:
        self.cal_X, self.cal_scores = cal_X, cal_scores
        self.calib = Calibrator(cal_scores)
        self.dr, self.ess_ok = None, True

    def _latest_matured(self, t: int, n: int) -> slice | None:
        """The last ``n`` rows whose labels have matured, if they are all usable."""
        a, b = t - self.cfg.h - n, t - self.cfg.h
        if self.first_valid is None or a < max(self.base, self.first_valid):
            return None
        rows = self._rows(a, b)
        return rows if (self.y[rows] >= 0).all() else None

    def _recalibrate(self, t: int) -> None:
        rows = self._latest_matured(t, self.cfg.r_cal)
        if rows is None:
            return
        X = self.X[rows].copy()
        self._set_calibration(X, lac_scores(self.head["model"].predict_proba(X), self.y[rows]))
        self.aci.reset()

    def _maybe_switch(self, t: int) -> None:
        cfg = self.cfg
        if len(self.heads) < 2 or t - self.last_switch < max(cfg.bank_window, cfg.bank_dwell):
            return
        rows = self._latest_matured(t, 2 * cfg.bank_window)
        if rows is None:
            return
        X, y = self.X[rows], self.y[rows]
        scores = np.vstack([lac_scores(h["model"].predict_proba(X), y) for h in self.heads])
        cur = next(k for k, h in enumerate(self.heads) if h is self.head)
        best = bank_pick(scores, cur, cfg)  # same rule as the replay engine
        if best is None:
            return
        self.head = self.heads[best]
        self._recalibrate(t)
        if self.cusum:
            self.cusum.S = 0.0
        if self.pending and self.pending["kind"] == "cusum":
            self.pending = None  # the stored model already fixes what the refit was for
        self.last_switch = t
        self._event(t, "switch", f"Switched back to a stored model: {self.head['name']}")

    def _check_ks(self, t: int) -> None:
        cfg = self.cfg
        if (
            self.ks is None
            or self.first_valid is None
            or t - cfg.window + 1 < max(self.base, self.first_valid)
        ):
            return
        cur = self.X[self._rows(t - cfg.window + 1, t + 1)]
        stat, _, alarm = self.ks.check(cur)
        self.ks_stat, self.ks_limit = float(stat), self.ks.threshold
        if not alarm:
            return
        self._event(t, "alarm_feature", "Input monitor alarm: the order book looks different")
        if self.pending is None:
            self.dr = DensityRatio(cfg.w_lo, cfg.w_hi).fit(self.cal_X, cur)
            self.calib = Calibrator(self.cal_scores, self.dr(self.cal_X))
            self.ess_ok = self.calib.ess >= cfg.min_ess
            self._event(t, "reweight", "Kept the model and reweighted the calibration data")
            if not self.ess_ok:
                self._trigger(t, "low_ess", "recal")

    # ------------------------------------------------------------------ report
    def _record_point(self, t: int) -> None:
        r = self.recent
        enough = len(r) >= 20  # two seconds of checked forecasts: charts start early, then settle
        mid = self.mid[self._i(t)]
        # The price over the second that just ended (ten steps): a one-second candle's open, high and low.
        sec = self.mid[max(self._i(t) - round(1 / STEP_SECONDS) + 1, 0) : self._i(t) + 1]
        sec = sec[np.isfinite(sec)]
        ohl = {}
        if len(sec):
            o, h, lo = (round(float(v), 6) for v in (sec[0], sec.max(), sec.min()))
            ohl = {"o": o, "h": h, "l": lo}
        point = {
            "s": round(t * STEP_SECONDS, 1),
            "mid": round(float(mid), 6) if np.isfinite(mid) else None,
            **ohl,
            "acc": round(sum(c for _, c, _ in r) / len(r), 4) if enough else None,
            "cov": round(sum(c for c, _, _ in r) / len(r), 4) if enough else None,
            "value": round(float(self.value), 2),
            "abst": round(sum(a for _, _, a in r) / len(r), 4) if enough else None,
            "size": round(sum(self.recent_size) / len(self.recent_size), 3) if self.recent_size else None,
            # Share of the last minute's forecasts with 0, 1, 2 and 3 answers (adds to 1).
            "mix": [round(self.recent_size.count(k) / len(self.recent_size), 3) for k in range(4)]
            if enough
            else None,
            "spread": round(2 * float(self.half_spread[self._i(t)]), 2),
            "imb": round(self.imbalance, 3),
            "act": round(self._activity, 4),
            "cusum": round(self.cusum.S / self.cusum.threshold, 3) if self.cusum else None,
            "ks": round(self.ks_stat / self.ks_limit, 3) if self.ks_stat is not None else None,
            # The forecast whose outcome just arrived: when made, what it said, whether right.
            **(self.last_call or {}),
        }
        self.series.append(point)
        self._tell("point", point)
        self._activity = 0.0
        self.series_count += 1

    def _latency(self) -> dict | None:
        if len(self.lat) < 20:
            return None
        ms = np.asarray(self.lat) * 1000
        out = {
            "mean": round(float(ms.mean()), 3),
            "p99": round(float(np.percentile(ms, 99)), 3),
            "max": round(float(ms.max()), 3),
        }
        if len(self.fc_lat) >= 20:  # the part that matters for trading: snapshot in, forecast out
            us = np.asarray(self.fc_lat) * 1e6
            out["forecast_us_p50"] = round(float(np.median(us)), 1)
            out["forecast_us_p99"] = round(float(np.percentile(us, 99)), 1)
        return out

    def _book_levels(self) -> dict | None:
        if self.book is None:
            return None
        bp, bs, ap, as_ = (np.asarray(v, dtype=float) for v in self.book)
        return {
            "bids": [[float(p), float(q)] for p, q in zip(bp, bs)],
            "asks": [[float(p), float(q)] for p, q in zip(ap, as_)],
            "imbalance": round(self.imbalance, 3),
        }

    def _monitors(self) -> dict:
        return {
            "cusum": round(float(self.cusum.S), 3) if self.cusum else None,
            "cusum_limit": round(float(self.cusum.threshold), 3) if self.cusum else None,
            "ks": round(self.ks_stat, 4) if self.ks_stat is not None else None,
            "ks_limit": round(float(self.ks_limit), 4) if self.ks_limit is not None else None,
            "calibration_size": int(len(self.cal_scores)) if self.cal_scores is not None else None,
            "effective_size": round(float(self.calib.ess), 1) if self.calib else None,
            "reweighted": self.dr is not None,
            "commit_target": self.commit_ctl.target,
            "commit_goal": round(float(self.commit_ctl.goal), 4),
            "commit_threshold": (
                round(float(self.commit_ctl.lam), 4) if np.isfinite(self.commit_ctl.lam) else None
            ),
        }

    def _warning(self) -> dict | None:
        """The newest market-change event while it is fresh: an alarm, or the recovery that followed it.
        An error alarm stays up as long as the retraining it set off is still running."""
        now = self.t * STEP_SECONDS
        for e in reversed(self.events):
            if e["type"] not in WARNINGS:
                continue
            age = now - e["s"]
            if age > WARN_SECONDS and not (e["type"] == "alarm_perf" and self.job is not None):
                return None
            level, title, text = WARNINGS[e["type"]]
            return {"level": level, "title": title, "text": text, "utc": e["utc"], "age_s": round(age)}
        return None

    def _calls(self) -> dict:
        """Directional calls: up or down, made only when the model is very sure (see ``call_target``)."""
        hours = self.n * STEP_SECONDS / 3600
        return {
            "target": self.call_target,
            "made": self.n_calls,
            "per_hour": round(self.n_calls / hours) if hours > 0 and self.n else None,
            "accuracy": round(self.n_calls_ok / self.n_calls, 4) if self.n_calls else None,
            "accuracy_when_moved": (
                round(self.n_calls_moved_ok / self.n_calls_moved, 4) if self.n_calls_moved else None
            ),
            "share_flat": round(1 - self.n_calls_moved / self.n_calls, 4) if self.n_calls else None,
            "threshold": round(float(self.call_ctl.lam), 4) if np.isfinite(self.call_ctl.lam) else None,
        }

    def snapshot(self, since: int = 0) -> dict:
        """Everything the live page shows; ``since`` = points the page already has."""
        i = self._i(self.t - 1) if self.t else 0
        n = max(self.n, 1)
        new = min(max(self.series_count - since, 0), len(self.series))
        return {
            "steps": self.t,
            "seconds": round(self.t * STEP_SECONDS, 1),
            "learning": self.head is None,
            "progress": round(self.warmup_progress(), 3),
            "mid": round(float(self.mid[i]), 8) if self.t else None,
            "spread_ticks": round(2 * float(self.half_spread[i]), 2) if self.t else None,
            "forecast": self.current,
            "alpha_t": round(self.aci.alpha_t, 4),
            "target_coverage": 1 - self.cfg.alpha,
            "theta": self.theta,
            "matured": self.n,
            "coverage": round(self.n_cov / n, 4) if self.n else None,
            "accuracy": round(self.n_correct / n, 4) if self.n else None,
            "abstention": round(self.n_abst / n, 4) if self.n else None,
            "commit_accuracy": round(self.n_commit_ok / self.n_commit, 4) if self.n_commit else None,
            "direction_accuracy": round(self.n_moved_ok / self.n_moved, 4) if self.n_moved else None,
            "calls": self._calls(),
            "coverage_by_class": [
                round(float(c / n_c), 4) if n_c else None for c, n_c in self.cov_by_class.tolist()
            ],
            "value_per_step": round(self.value / n, 4) if self.n else None,
            "model": self.head["name"] if self.head else None,
            "models": [h["name"] for h in self.heads],
            "training": self.job is not None,
            "events": list(self.events)[-40:],
            "confusion": self.confusion.tolist(),
            "set_sizes": self.set_sizes.tolist(),
            "counts": dict(self.counts),
            "latency_ms": self._latency(),
            "book": self._book_levels(),
            "monitors": self._monitors(),
            "warning": self._warning(),
            "series_count": self.series_count,
            "series": list(self.series)[len(self.series) - new :] if new else [],
        }

    def close(self) -> None:
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------------------ network


def _levels(side: list, n: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(side[:n], dtype=float)
    return a[:, 0], a[:, 1]


def parse_depth(raw: str | bytes, n: int = LEVELS) -> tuple | None:
    """Top ``n`` levels from one combined-stream depth message, or None if it is unusable.

    Exchanges occasionally send messages without book data (errors, notices, partial
    payloads). Live mode must skip those instead of stopping (8 Dec 2026: one such message
    ended both the recorder and a 2-day live session).
    """
    try:
        d = json.loads(raw)["data"]
        bp, bs = _levels(d["bids"], n)
        ap, as_ = _levels(d["asks"], n)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if len(bp) < n or len(ap) < n:
        return None
    return bp, bs, ap, as_


def infer_tick_from_levels(prices: np.ndarray) -> float:
    gaps = np.round(np.abs(np.diff(np.sort(prices))), 10)
    gaps = gaps[gaps > 0]
    if not len(gaps):
        raise ValueError("cannot infer the tick size from one snapshot")
    return float(gaps.min())


class LiveRunner:
    """Streams one Binance symbol into a ``LiveEngine`` on a background thread."""

    def __init__(
        self,
        symbol: str,
        url: str = FEED_URL,
        call_target: float = DEFAULT_CALL_TARGET,
        log_dir: str | None = None,
        webhook: str | None = None,
    ):
        self.symbol, self.url = symbol, url.format(symbol=symbol)
        self.call_target, self.log_dir, self.webhook_url = call_target, log_dir, webhook
        self.audit = self.webhook = None
        self.note = ""  # a standing warning shown after the status message (e.g. the log folder failed)
        spare = [f.format(symbol=symbol) for f in FEED_FALLBACKS] if url == FEED_URL else []
        self.urls = [self.url, *spare]
        self._try = 0
        self.engine: LiveEngine | None = None
        self.status, self.message = "connecting", "Connecting to Binance"
        self.lock = threading.Lock()
        self.latest, self.skipped = None, 0
        self.last_msg = 0.0
        self.started = datetime.now(timezone.utc)
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.shipped = load_live_model(symbol)
        self.thread = threading.Thread(target=self._thread, name=f"live-{symbol}", daemon=True)

    def start(self) -> LiveRunner:
        self.thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._loop:
            self._loop.call_soon_threadsafe(lambda: None)
        with self.lock:
            if self.engine:
                self.engine.close()
            for sink in (self.audit, self.webhook):
                if sink:
                    sink.close()

    def ops(self) -> dict:
        """Counters of the optional log and webhook, for the metrics page."""
        out = {}
        if self.audit:
            out["audit_lines_total"] = self.audit.lines
        if self.webhook:
            out.update(webhook_sent_total=self.webhook.sent, webhook_failed_total=self.webhook.failed)
            out["webhook_dropped_total"] = self.webhook.dropped
        return out

    def state(self, since: int = 0) -> dict:
        with self.lock:
            snap = self.engine.snapshot(since) if self.engine else {}
        return {
            "symbol": self.symbol,
            "status": self.status,
            "message": self.message,
            "skipped_messages": self.skipped,
            "started_utc": self.started.strftime("%Y-%m-%d %H:%M UTC"),
            "shipped_model": self.shipped is not None,
            "audit_log": str(self.audit.path) if self.audit else None,
            **snap,
        }

    def export_csv(self) -> str:
        """The charted session, one row per second of stream time, for the judges' spreadsheets."""
        cols = ("s", "mid", "cov", "acc", "abst", "size", "value", "spread", "imb", "cusum", "ks")
        with self.lock:
            rows = list(self.engine.series) if self.engine else []
        lines = [",".join(cols)]
        lines += [",".join("" if r.get(c) is None else str(r[c]) for c in cols) for r in rows]
        return "\n".join(lines) + "\n"

    def _thread(self) -> None:
        self._loop = asyncio.new_event_loop()
        try:
            self._loop.run_until_complete(self._run())
        except Exception as e:  # noqa: BLE001 - shown on the page instead of a silent death
            self.status, self.message = "error", f"Live mode stopped: {e}"
        finally:
            self._loop.close()

    async def _run(self) -> None:
        import certifi
        import websockets

        ctx = ssl.create_default_context(cafile=certifi.where())
        backoff = 1.0
        while not self._stop.is_set():
            ticker = None
            try:
                url = self.urls[self._try % len(self.urls)]
                async with websockets.connect(
                    url, ssl=ctx, ping_interval=20, open_timeout=10, max_size=2**22
                ) as ws:
                    backoff = 1.0
                    ticker = asyncio.create_task(self._tick())
                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        book = parse_depth(raw)
                        if book is None:  # malformed or thin message: skip it, never die
                            self.skipped += 1
                            continue
                        bp, bs, ap, as_ = book
                        self.latest, self.last_msg = book, time.monotonic()
                        if self.engine is None:
                            self._make_engine(np.r_[bp, ap])
            except (OSError, asyncio.TimeoutError, websockets.WebSocketException) as e:
                self.status = "reconnecting"
                self.message = (
                    f"Cannot reach Binance ({type(e).__name__}). Check the internet or turn off a VPN. "
                    f"Trying again in {backoff:.0f} s"
                )
                self._try += 1  # the next attempt uses the next address
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 15)
            except Exception as e:  # noqa: BLE001 - one bad moment must not end a live session
                self.status = "reconnecting"
                self.message = f"Unexpected error ({type(e).__name__}: {e}); retrying in {backoff:.0f} s"
                self._try += 1
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 15)
            finally:
                if ticker:
                    ticker.cancel()

    def _make_engine(self, prices: np.ndarray) -> None:
        with self.lock:
            if self.shipped:
                engine = LiveEngine.from_saved(self.shipped, call_target=self.call_target)
            else:
                engine = LiveEngine(infer_tick_from_levels(prices), call_target=self.call_target)
            if self.log_dir:
                try:
                    self.audit = AuditLog(self.log_dir, self.symbol)
                    engine.sinks.append(self.audit)
                except OSError as e:  # forecasting matters more than the log: go on without it
                    self.audit = None
                    self.note = f"Cannot open the log folder {self.log_dir} ({e}); no log is written."
            if self.webhook_url:
                self.webhook = Webhook(self.webhook_url, self.symbol)
                engine.sinks.append(self.webhook)
            self.engine = engine  # last: a failure above leaves no half-built engine behind

    async def _tick(self) -> None:
        """Step the engine on a 100 ms clock with the latest book (like the recorded data)."""
        nxt = time.monotonic()
        while not self._stop.is_set():
            nxt += STEP_SECONDS
            delay = nxt - time.monotonic()
            if delay < -1.0:  # fell far behind (laptop slept): skip ahead, do not burst
                nxt = time.monotonic()
            await asyncio.sleep(max(delay, 0.0))
            if self.engine is None or self.latest is None:
                continue
            if time.monotonic() - self.last_msg > 2.0:
                self.status, self.message = "stale", "No data from Binance for over 2 seconds"
                continue
            try:
                with self.lock:
                    self.engine.step(*self.latest)
                    learning = self.engine.head is None
            except Exception as e:  # noqa: BLE001 - say so on the page instead of going quiet
                self.status, self.message = "error", f"Forecasting stopped: {e}"
                break
            self.status = "learning" if learning else "live"
            self.message = (
                "Learning this market from the stream before forecasting"
                if learning
                else "Forecasting the next second, every 100 ms"
            )
            if self.note:
                self.message += f". {self.note}"
