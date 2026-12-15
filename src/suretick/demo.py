"""Build the data behind the web app: one market, four policies, small JSON.

``payload_from_prepared`` runs the policies and returns plain dicts of rolling accuracy,
rolling coverage, cumulative quote-pull value, event markers and a summary table. The app
ships with seed-0 results for every simulated scenario (``suretick build-demo`` regenerates
them) and can rebuild any seed, or analyse an uploaded order book, on request.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .experiment import Prepared
    from .stream import StreamResult

# The simulation modules (scikit-learn, LightGBM, ...) are imported inside the functions that
# need them, so `suretick serve` starts instantly and only loads them when a run is requested.

WEB_DIR = Path(__file__).parent / "web"
DATA_DIR = WEB_DIR / "data"
POLICY_ORDER = ("regime_bank", "shift_aware", "ks_retrain", "static")
LABELS = {
    "regime_bank": "Shift-aware + regime memory (ours)",
    "shift_aware": "Shift-aware, no memory (ours)",
    "ks_retrain": "Retrain on every KS alarm",
    "static": "Static (never updates)",
}
SCENARIOS = {
    "both": {
        "title": "A harmless shift, then a harmful one",
        "story": (
            "At about 7 minutes the book gets thin and wide, but price still follows the same rule. "
            "At about 17 minutes the rule itself flips. Watch which policies notice the difference."
        ),
    },
    "recurring": {
        "title": "A harmful regime that comes, goes and returns",
        "story": (
            "The rule flips at about 7 minutes, the market recovers at about 20 minutes, and the "
            "harmful regime comes back at about 28 minutes. A model with regime memory switches "
            "back to the right model about a minute after each change."
        ),
    },
    "covariate_only": {
        "title": "Only a harmless shift",
        "story": (
            "The book changes shape but the price rule does not. The right reaction is to avoid "
            "overreacting: keep the model and keep the 90% promise. The error alarm can still trip and try a "
            "retrain (the △ marks); the new model is adopted only if it beats the old one."
        ),
    },
    "concept_only": {
        "title": "Only a harmful shift",
        "story": (
            "The price rule flips with no warning in the inputs. Input-only monitors such as KS "
            "see little; watching the model's own errors catches it."
        ),
    },
    "crash": {
        "title": "A market crash, an aftershock and a recovery",
        "story": (
            "At about 7 minutes the book empties (a tenth of the depth), the spread blows out, prices jump "
            "around three times as much and imbalance predicts the opposite move. At about 12 minutes an "
            "aftershock: still thin, the old rule only half back. At about 20 minutes the market returns to "
            "normal. Watch whether each approach keeps its promise through the crash, and how fast it "
            "recovers."
        ),
    },
    "null": {
        "title": "A calm market, no shift at all",
        "story": ("Nothing changes. A good system stays quiet: few false alarms and no needless retraining."),
    },
}
STRIDE_SECONDS = 5  # one chart point every 5 s
ROLL_SECONDS = 60  # rolling window: 1 minute


def _run_one(args: tuple):
    from .stream import POLICIES, run_stream

    X, y, name, cfg, train, cal, start, seed = args
    return run_stream(X, y, POLICIES[name], cfg, train, cal, start, seed=seed)


def run_policies(P: Prepared, names: tuple[str, ...], cfg, seed: int, workers: int | None = None) -> dict:
    """Replay each policy on the prepared stream. They do not depend on each other, so on a computer with
    spare cores they run side by side (about twice as fast); the answers are the same either way."""
    jobs = [(P.X, P.y, n, cfg, P.train, P.cal, P.start, seed) for n in names]
    if workers is None:
        workers = min(len(names), 4 if (os.cpu_count() or 1) >= 4 else 1)
    if workers > 1 and len(names) > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                return dict(zip(names, pool.map(_run_one, jobs)))
        except (OSError, BrokenProcessPool):  # cannot start processes here (or one died): do it one by one
            pass
    return {n: _run_one(j) for n, j in zip(names, jobs)}


def _minutes(idx: np.ndarray, start: int, step_seconds: float) -> list[float]:
    return [round(float((i - start) * step_seconds / 60), 3) for i in idx]


def _events(res: StreamResult, start: int, step_seconds: float) -> list[dict]:
    out = []
    for e in res.events:
        if e["type"] == "alarm" and e["kind"] in ("cusum", "page_hinkley"):
            kind = "alarm_perf"
        elif e["type"] == "alarm":
            kind = "alarm_feature"
        elif e["type"] == "refit":
            kind = "refit_new" if e.get("kept") == "new" else "refit_old"
        elif e["type"] in ("reweight", "switch"):
            kind = e["type"]
        else:
            continue
        out.append(
            {"t": round((e["t"] - start) * step_seconds / 60, 3), "type": kind, "detail": e.get("kind", "")}
        )
    return out


TRUST_WAYS = ("every", "commit", "trust")
TRUST_STATES = ("healthy", "stand_down", "adapted")


def _trust_payload(P: Prepared, res: StreamResult, cfg, seed: int, take: np.ndarray) -> dict | None:
    """What a trading desk would have done with the frozen ``static`` model: act on every
    forecast, on the commit rule alone, or on the trust layer. Cumulative value for each (in
    ticks), the layer's state at each chart point, and its stand-down / remap / recovery marks."""
    from .conformal import commit_decisions
    from .metrics import side_value_steps
    from .trust import TrustConfig, TrustLayer, replay

    if res.cal_probs is None:
        return None
    layer = TrustLayer(TrustConfig(horizon=cfg.h, seed=seed)).calibrate(res.cal_probs, P.y[P.cal])
    tr = replay(layer, res.probs, P.y, res.start, res.end, cfg.h)
    idx = np.arange(res.start, res.end)
    pred = res.probs[idx].argmax(1)
    guess = np.where(pred == 2, 1, np.where(pred == 0, -1, 0))
    commit = commit_decisions(res.probs, P.y, res.start, res.end, cfg.h)[idx]
    sides = {"every": guess, "commit": np.where(commit, guess, 0), "trust": tr.side}
    ways = {k: np.cumsum(side_value_steps(v, P.move[idx], P.half_spread[idx])) for k, v in sides.items()}
    states = np.array([TRUST_STATES.index(v) for v in tr.state])
    names = {"stand_down": "stand_down", "adapted": "adapted", "recovered": "recovered"}
    return {
        "ways": {k: [round(float(v[i]), 2) for i in take] for k, v in ways.items()},
        "total": {k: round(float(v[-1]), 1) for k, v in ways.items()},
        "state": [int(states[i]) for i in take],
        "events": [
            {"t": round(e["t"] * P.step_seconds / 60, 3), "type": names[e["type"]]}
            for e in tr.events
            if e["type"] in names
        ],
    }


def _price_payload(P: Prepared, start: int, end: int, stride: int, sample: np.ndarray) -> dict:
    """Open, high, low and close of the mid price in each chart bucket (the rows up to and
    including each chart point), so the page can draw candles and the forecasts on top of them."""
    o, h, lo, c = [], [], [], []
    for s in sample:
        seg = P.mid[max(s - stride + 1, start) : s + 1]
        seg = seg[np.isfinite(seg)]
        if not len(seg):  # a gap in the feed: carry the last close
            seg = np.array([c[-1] if c else np.nan])
        o.append(seg[0]), h.append(seg.max()), lo.append(seg.min()), c.append(seg[-1])
    digits = 6
    return {
        k: [None if not np.isfinite(v) else round(float(v), digits) for v in col]
        for k, col in zip("ohlc", (o, h, lo, c))
    }


def _clean(d: dict) -> dict:
    return {
        k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else None if isinstance(v, float) else v)
        for k, v in d.items()
    }


def payload_from_prepared(
    P: Prepared,
    title: str,
    story: str,
    meta: dict | None = None,
    policies: tuple[str, ...] = POLICY_ORDER,
    seed: int = 0,
) -> dict:
    """Run ``policies`` on a prepared stream and package the results for the app.

    Shared by the simulations, the real-market replays and user-uploaded data, so all
    three are drawn by the same charts. ``P.shifts`` labels may be display text."""
    from .metrics import quote_value_steps, rolling, summarize
    from .stream import StreamConfig

    cfg = StreamConfig()
    results = run_policies(P, policies, cfg, seed)
    start, end = P.start, next(iter(results.values())).end
    idx = np.arange(start, end)
    stride = max(1, round(STRIDE_SECONDS / P.step_seconds))
    roll = max(2, round(ROLL_SECONDS / P.step_seconds))
    if len(idx) < roll + stride:
        raise ValueError("the live part of the stream is too short to chart")
    sample = idx[roll - 1 :: stride]
    pol: dict[str, dict] = {}
    for name, res in results.items():
        correct = (res.pred[idx] == P.y[idx]).astype(float)
        covered = res.sets[idx, P.y[idx]].astype(float)
        v_sets, _ = quote_value_steps(res, idx, P.move, P.half_spread)
        acc, cov = rolling(correct, roll), rolling(covered, roll)
        cum = np.cumsum(v_sets)
        take = sample - start
        during = max(1, round(150 / P.step_seconds))  # "during a shift" = its first 2.5 minutes
        summary = summarize(res, P.shifts, P.step_seconds, during=during, alpha=cfg.alpha, econ=P.econ)
        pol[name] = {
            "label": LABELS[name],
            "accuracy": [round(float(acc[i]), 4) for i in take],
            "coverage": [round(float(cov[i]), 4) for i in take],
            "value": [round(float(cum[i]), 2) for i in take],
            # What the model said at each chart point: -1 fall, 0 flat, 1 rise; whether it was right
            # (once the outcome matured); and whether it was sure (a one-answer set).
            "call": [int(res.pred[start + i]) - 1 for i in take],
            "hit": [int(res.pred[start + i] == P.y[start + i]) for i in take],
            "sure": [int(res.sets[start + i].sum() == 1) for i in take],
            "events": _events(res, start, P.step_seconds),
            "summary": _clean(summary),
        }
    out = {
        **(meta or {}),
        "seed": seed,
        "title": title,
        "story": story,
        "target_coverage": 1 - cfg.alpha,
        "x": _minutes(sample, start, P.step_seconds),
        "shifts": [{"t": round((s - start) * P.step_seconds / 60, 3), "label": n} for s, n in P.shifts],
        "policies": pol,
        "price": _price_payload(P, start, end, stride, sample),
    }
    if "static" in results:
        trust = _trust_payload(P, results["static"], cfg, seed, sample - start)
        if trust:
            out["trust"] = trust
    return out


def build_payload(scenario: str, seed: int = 0, policies: tuple[str, ...] = POLICY_ORDER) -> dict:
    """Run ``policies`` on one synthetic scenario and package the results for the app."""
    from .experiment import prepare_synthetic
    from .stream import StreamConfig

    P = prepare_synthetic(scenario, seed, StreamConfig())
    info = SCENARIOS[scenario]
    return payload_from_prepared(P, info["title"], info["story"], {"scenario": scenario}, policies, seed)


def build_demo(
    out_dir: Path = DATA_DIR,
    seed: int = 0,
    jobs: int = 5,
    seeds: tuple[int, ...] | None = None,
    keep_existing: bool = False,
) -> list[Path]:
    """Regenerate the shipped demo data (about a minute on several cores for one seed).

    ``seeds`` builds several runs per scenario, so the app can show them at once instead of simulating
    (a run on the spot takes 15 to 30 seconds). ``keep_existing`` leaves files that are already there
    untouched. The index lists every seed that exists for each scenario; ``seed`` is the one shown first."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(SCENARIOS)
    want = [(n, s) for s in (seeds if seeds is not None else (seed,)) for n in names]
    todo = [(n, s) for n, s in want if not (keep_existing and (out_dir / f"{n}_seed{s}.json").exists())]
    paths = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        payloads = list(pool.map(build_payload, [n for n, _ in todo], [s for _, s in todo]))
    for (name, s), payload in zip(todo, payloads):
        path = out_dir / f"{name}_seed{s}.json"
        path.write_text(json.dumps(payload, separators=(",", ":")))
        paths.append(path)
    index = [
        {
            "scenario": n,
            "title": SCENARIOS[n]["title"],
            "story": SCENARIOS[n]["story"],
            "seed": seed,
            "seeds": sorted(int(f.stem.rsplit("_seed", 1)[1]) for f in out_dir.glob(f"{n}_seed*.json")),
        }
        for n in names
    ]
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    return paths
