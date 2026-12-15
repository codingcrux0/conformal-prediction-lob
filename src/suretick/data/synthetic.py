"""Synthetic limit order book (LOB) stream with regime shifts injected at known steps.

Why synthetic data: public LOB data carries no labels saying *when* the market changed,
so detection delay cannot be measured on it. Here we choose the shift times ourselves.

The generator is deliberately simple and its rules are explicit:

* A hidden "buy pressure" ``f`` follows an AR(1) process (it is autocorrelated, like real
  order flow). ``tanh(f)`` in (-1, 1) is the true book imbalance.
* Queue sizes on each side reflect that imbalance, times random noise, times ``depth_scale``.
* The fair price moves by ``impact * a * tanh(f) + noise`` ticks per step.
* The quoted best bid/ask sit on a tick grid around the fair price, ``spread`` ticks apart.

Regime types (what each shift changes):

* ``covariate``: depth and spread change, so P(x) moves, but the price rule is untouched,
  so P(y | x) is (nearly) the same. A good monitor should *not* force a refit here.
* ``concept``: ``impact`` flips sign (imbalance becomes contrarian, as with spoofing),
  so P(y | x) breaks. This is the harmful shift that must trigger a refit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STEP_SECONDS = 0.1  # one snapshot every 100 ms, like a 100 ms exchange depth stream


@dataclass(frozen=True)
class Regime:
    """Parameters that a shift is allowed to change."""

    name: str = "calm"
    depth_scale: float = 1.0  # multiplies every queue size
    spread_extra: float = 0.3  # spread = 1 + Poisson(spread_extra) ticks
    impact: float = 1.0  # sign and strength of imbalance -> price
    noise_scale: float = 1.0  # multiplies the random price noise (a volatile market moves more at random)


CALM = Regime()
# Thin, wide book (e.g. around a news release); the price rule is unchanged.
COVARIATE = Regime("covariate", depth_scale=0.35, spread_extra=1.5, impact=1.0)
# Same thin book, but imbalance now predicts the opposite move.
CONCEPT = Regime("concept", depth_scale=0.35, spread_extra=1.5, impact=-0.7)
CONCEPT_FROM_CALM = Regime("concept", impact=-0.7)
# The price stops responding to imbalance at all: the signal is gone, nothing to learn again.
SIGNAL_LOST = Regime("lost", impact=0.0)
# The market goes back to normal: same parameters as CALM, but named so it counts as a shift.
RETURN_TO_CALM = Regime("return")
# A crash: the book empties and the spread blows out, prices jump around three times as much at random, and
# imbalance now predicts the opposite move. Then an aftershock: still thin, the old rule only half back.
CRASH = Regime("crash", depth_scale=0.12, spread_extra=6.0, impact=-1.2, noise_scale=3.0)
AFTERSHOCK = Regime("aftershock", depth_scale=0.4, spread_extra=2.0, impact=0.4, noise_scale=1.5)


@dataclass(frozen=True)
class Scenario:
    """A stream: ``segments`` is a list of (start_step, regime), first start must be 0."""

    name: str
    n_steps: int
    segments: tuple[tuple[int, Regime], ...]

    def shifts(self) -> list[tuple[int, str]]:
        """Ground truth: (step, label) for every change after the start. A repeated regime
        name gets a number (concept, concept2) so every shift has a unique label."""
        seen: dict[str, int] = {}
        out = []
        for s, r in self.segments[1:]:
            seen[r.name] = seen.get(r.name, 0) + 1
            out.append((s, r.name if seen[r.name] == 1 else f"{r.name}{seen[r.name]}"))
        return out


def make_scenario(kind: str, n_steps: int | None = None) -> Scenario:
    """Named scenarios used in the benchmark. Train/calibrate on the first 8000 steps.
    ``recurring``: the harmful regime comes, goes, and comes back (needs a longer stream)."""
    cov_at, con_at = 12_000, 18_000
    n_steps = n_steps or (34_000 if kind == "recurring" else 26_000)
    table = {
        "null": ((0, CALM),),
        "signal_lost": ((0, CALM), (cov_at, SIGNAL_LOST)),
        "covariate_only": ((0, CALM), (cov_at, COVARIATE)),
        "concept_only": ((0, CALM), (cov_at, CONCEPT_FROM_CALM)),
        "both": ((0, CALM), (cov_at, COVARIATE), (con_at, CONCEPT)),
        "recurring": (
            (0, CALM),
            (12_000, CONCEPT_FROM_CALM),
            (20_000, RETURN_TO_CALM),
            (25_000, CONCEPT_FROM_CALM),
        ),
        "crash": ((0, CALM), (12_000, CRASH), (15_000, AFTERSHOCK), (20_000, RETURN_TO_CALM)),
    }
    if kind not in table:
        raise ValueError(f"unknown scenario {kind!r}; choose from {sorted(table)}")
    return Scenario(kind, n_steps, table[kind])


@dataclass(frozen=True)
class GeneratorParams:
    n_levels: int = 5
    tick: float = 0.01
    start_price: float = 100.0
    phi: float = 0.97  # AR(1) persistence of hidden pressure
    sigma_f: float = 0.2  # AR(1) innovation size
    drift_ticks: float = 0.3  # price drift per step at full imbalance
    noise_ticks: float = 0.5  # random price noise per step
    base_size: float = 50.0  # mean level-1 queue size
    size_noise: float = 0.25  # log-normal noise on sizes


def generate(scenario: Scenario, seed: int, params: GeneratorParams | None = None) -> pd.DataFrame:
    """Simulate the stream. Returns one row per step with book levels and ground truth.

    Columns: ``ts`` (seconds), ``regime``, ``bid_px_i``, ``bid_sz_i``, ``ask_px_i``,
    ``ask_sz_i`` for i = 1..n_levels.
    """
    p = params or GeneratorParams()
    rng = np.random.default_rng(seed)
    n, L = scenario.n_steps, p.n_levels

    # Per-step regime parameters as arrays.
    starts = [s for s, _ in scenario.segments]
    if starts[0] != 0 or starts != sorted(starts):
        raise ValueError("segments must start at 0 and be sorted")
    seg_idx = np.searchsorted(starts, np.arange(n), side="right") - 1
    regimes = [r for _, r in scenario.segments]
    depth = np.array([r.depth_scale for r in regimes])[seg_idx]
    spread_extra = np.array([r.spread_extra for r in regimes])[seg_idx]
    impact = np.array([r.impact for r in regimes])[seg_idx]
    noise_scale = np.array([r.noise_scale for r in regimes])[seg_idx]
    names = np.array([r.name for r in regimes], dtype=object)[seg_idx]

    # Hidden pressure (AR(1)) and true imbalance.
    eps = rng.normal(0.0, p.sigma_f, n)
    f = np.empty(n)
    f[0] = eps[0] / np.sqrt(1 - p.phi**2)
    for t in range(1, n):
        f[t] = p.phi * f[t - 1] + eps[t]
    imb = np.tanh(f)

    # Fair price in ticks: moves with today's imbalance times the regime's impact.
    steps = impact * p.drift_ticks * imb + rng.normal(0.0, p.noise_ticks, n) * noise_scale
    fair = p.start_price / p.tick + np.concatenate([[0.0], np.cumsum(steps[:-1])])

    spread = 1 + rng.poisson(spread_extra)  # integer ticks
    best_bid = np.floor(fair - spread / 2.0)
    best_ask = best_bid + spread

    out = {"ts": np.arange(n) * STEP_SECONDS, "regime": names}
    lvl = np.arange(L)
    size_shape = 1.0 + 0.3 * lvl  # deeper levels hold more volume
    # Imbalance shows up strongly at level 1 and fades with depth.
    tilt = np.outer(imb, 1.0 / (1.0 + lvl))
    noise_b = rng.lognormal(0.0, p.size_noise, (n, L))
    noise_a = rng.lognormal(0.0, p.size_noise, (n, L))
    bid_sz = p.base_size * depth[:, None] * size_shape * (1 + tilt) * noise_b
    ask_sz = p.base_size * depth[:, None] * size_shape * (1 - tilt) * noise_a
    for i in range(L):
        out[f"bid_px_{i + 1}"] = (best_bid - i) * p.tick
        out[f"ask_px_{i + 1}"] = (best_ask + i) * p.tick
        out[f"bid_sz_{i + 1}"] = np.maximum(bid_sz[:, i], 1.0).round()
        out[f"ask_sz_{i + 1}"] = np.maximum(ask_sz[:, i], 1.0).round()
    return pd.DataFrame(out)
