"""Turn an order book into (X, y, train, cal, start): the inputs of ``run_stream``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data.synthetic import STEP_SECONDS, generate, make_scenario
from .features import (
    build_features,
    forward_move_ticks,
    infer_tick,
    mid_price,
    purged_split,
    theta_balanced,
    theta_from_spread,
    to_class,
)
from .stream import POLICIES, StreamConfig, StreamResult, periodic_policy, run_stream


@dataclass
class Prepared:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    train: slice
    cal: slice
    start: int
    theta: float
    shifts: list[tuple[int, str]]
    step_seconds: float
    move: np.ndarray  # forward mid-price move over h steps, in ticks
    half_spread: np.ndarray  # half the quoted spread at each row, in ticks
    mid: np.ndarray  # mid price at each row, in the book's own units

    @property
    def econ(self) -> tuple[np.ndarray, np.ndarray]:
        return self.move, self.half_spread


def prepare(
    book: pd.DataFrame,
    cfg: StreamConfig,
    n_train: int,
    n_cal: int,
    shifts: list[tuple[int, str]] | None = None,
    step_seconds: float = STEP_SECONDS,
    theta_rule: str = "spread",
) -> Prepared:
    """Features, dead-band labels and purged windows. The dead-band theta is fixed from
    the training window only (it is part of the label definition, so it never changes).
    ``theta_rule``: "spread" (half the median spread) or "balanced" (equal classes)."""
    tick = infer_tick(book)
    feats = build_features(book, cfg.h, tick)
    finite = np.isfinite(feats.to_numpy()).all(axis=1)
    first = int(np.argmax(finite))  # first row after every trailing window has filled
    train, cal = purged_split(first, n_train, n_cal, cfg.embargo)
    if cal.stop + cfg.h > len(book):
        raise ValueError(
            "book too short for the requested train and calibration windows: "
            f"need {cal.stop + cfg.h} rows, have {len(book)}"
        )
    move = forward_move_ticks(book, cfg.h, tick)
    if theta_rule == "spread":
        theta = theta_from_spread(feats["spread_ticks"].iloc[train])
    elif theta_rule == "balanced":
        theta = theta_balanced(move.iloc[train])
    else:
        raise ValueError(f"unknown theta_rule {theta_rule!r}")
    y = to_class(move, theta)
    return Prepared(
        X=feats.to_numpy(dtype=float),
        y=y,
        feature_names=list(feats.columns),
        train=train,
        cal=cal,
        start=cal.stop + cfg.h,  # first step whose calibration labels have all matured
        theta=theta,
        shifts=shifts or [],
        step_seconds=step_seconds,
        move=move.to_numpy(dtype=float),
        half_spread=feats["spread_ticks"].to_numpy(dtype=float) / 2,
        mid=mid_price(book).to_numpy(dtype=float),
    )


def prepare_synthetic(kind: str, seed: int, cfg: StreamConfig) -> Prepared:
    """Synthetic scenario: ~10 min train, ~3 min calibration, then the live stream."""
    sc = make_scenario(kind)
    book = generate(sc, seed)
    return prepare(book, cfg, n_train=5800, n_cal=1990, shifts=sc.shifts())


BASELINES = ("static", "aci_only", "ks_retrain", "ph_retrain")
OURS = ("shift_aware", "regime_bank")


def run_all_policies(P: Prepared, cfg: StreamConfig, seed: int = 0) -> dict[str, StreamResult]:
    """Our policy, every baseline, and a periodic retrain matched to our refit count."""
    common = dict(X=P.X, y=P.y, cfg=cfg, train=P.train, cal=P.cal, start=P.start, seed=seed)
    results = {name: run_stream(policy=POLICIES[name], **common) for name in OURS}
    for name in BASELINES:
        results[name] = run_stream(policy=POLICIES[name], **common)
    n = max(len(results["shift_aware"].refits()), 1)
    length = results["static"].end - P.start
    every = max(int(length / n) - cfg.refit_delay, 1)
    results["periodic"] = run_stream(policy=periodic_policy(every), **common)
    return results
