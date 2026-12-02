"""Synthetic Limit Order Book (LOB) stream with known regime-shift timestamps.

Generates top-N bid/ask price & volume snapshots across three regimes:
1. Calm: baseline order-book dynamics and positive OFI -> price impact.
2. Covariate shift P(x): order sizes and flow variance jump, while P(y|x) holds.
3. Concept shift P(y|x): price-impact relationship breaks/inverts (adverse selection).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticShiftSchedule:
    """Exact ground-truth timestamps (step indices) for injected shifts."""

    n_steps: int = 3000
    covariate_shift_step: int = 1200
    concept_shift_step: int = 2000
    n_levels: int = 5
    seed: int = 42


def generate_synthetic_lob(
    schedule: SyntheticShiftSchedule | None = None,
) -> pd.DataFrame:
    """Simulate a multi-level LOB stream with injected covariate and concept shifts.

    Returns a DataFrame with columns:
      - step, regime, true_shift_type
      - mid_price, spread
      - bid_p1..bid_pN, bid_v1..bid_vN, ask_p1..ask_pN, ask_v1..ask_vN
    """
    cfg = schedule or SyntheticShiftSchedule()
    rng = np.random.default_rng(cfg.seed)

    n = cfg.n_steps
    levels = cfg.n_levels
    tick = 0.01

    # Latent persistent order-flow pressure (autocorrelated AR(1), realistic for LOBs)
    pressure = np.zeros(n)
    spread = np.zeros(n)
    mid_price = np.zeros(n)
    mid_price[0] = 100.0

    bid_p = np.zeros((n, levels))
    ask_p = np.zeros((n, levels))
    bid_v = np.zeros((n, levels))
    ask_v = np.zeros((n, levels))

    regimes = np.empty(n, dtype=object)
    shift_types = np.empty(n, dtype=object)

    for t in range(n):
        if t < cfg.covariate_shift_step:
            regime = "calm"
            shift_type = "none"
            vol_scale = 1.0
            base_spread_ticks = 2.0
            impact_sign = 1.0
            noise_std = 0.008
        elif t < cfg.concept_shift_step:
            regime = "covariate_shift"
            shift_type = "covariate"
            # Covariate shift P(x): volume and spread expand sharply,
            # but positive buy pressure still pushes mid-price up.
            vol_scale = 3.0
            base_spread_ticks = 4.0
            impact_sign = 1.0
            noise_std = 0.008
        else:
            regime = "concept_shift"
            shift_type = "concept"
            # Concept shift P(y|x): apparent book pressure reverses / breaks
            # (e.g., spoofing & adverse selection after macro shock).
            vol_scale = 2.5
            base_spread_ticks = 5.0
            impact_sign = -1.2
            noise_std = 0.015

        regimes[t] = regime
        shift_types[t] = shift_type

        if t > 0:
            pressure[t] = 0.72 * pressure[t - 1] + rng.normal(0.0, 0.65)
            # Mid-price moves at t based on previous step's latent pressure
            drift = impact_sign * 0.025 * pressure[t - 1]
            mid_price[t] = max(10.0, mid_price[t - 1] + drift + rng.normal(0.0, noise_std))
        else:
            pressure[t] = rng.normal(0.0, 0.5)

        cur_spread = max(tick, (base_spread_ticks + rng.exponential(0.5)) * tick)
        spread[t] = cur_spread
        half_spread = 0.5 * cur_spread

        # Build L1..LN bid/ask prices and volumes reflecting current pressure
        buy_bias = float(np.clip(pressure[t], -2.5, 2.5))
        for lvl in range(levels):
            offset = lvl * tick
            bid_p[t, lvl] = mid_price[t] - half_spread - offset
            ask_p[t, lvl] = mid_price[t] + half_spread + offset

            level_decay = 1.0 / (1.0 + 0.35 * lvl)
            b_mean = max(5.0, (40.0 + 18.0 * buy_bias) * vol_scale * level_decay)
            a_mean = max(5.0, (40.0 - 18.0 * buy_bias) * vol_scale * level_decay)
            bid_v[t, lvl] = rng.gamma(shape=4.0, scale=b_mean / 4.0)
            ask_v[t, lvl] = rng.gamma(shape=4.0, scale=a_mean / 4.0)

    data: dict[str, np.ndarray] = {
        "step": np.arange(n),
        "regime": regimes,
        "true_shift_type": shift_types,
        "mid_price": mid_price,
        "spread": spread,
    }
    for lvl in range(levels):
        idx = lvl + 1
        data[f"bid_p{idx}"] = bid_p[:, lvl]
        data[f"bid_v{idx}"] = bid_v[:, lvl]
        data[f"ask_p{idx}"] = ask_p[:, lvl]
        data[f"ask_v{idx}"] = ask_v[:, lvl]

    return pd.DataFrame(data)


if __name__ == "__main__":
    df = generate_synthetic_lob()
    print(f"Generated {len(df)} synthetic LOB rows; regimes: {df['regime'].value_counts().to_dict()}")
