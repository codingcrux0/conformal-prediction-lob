"""Order book feature engineering and dead-band label generation.

Implements multi-level Order-Flow Imbalance (Cont, Kukanov & Stoikov, 2014),
queue imbalance, spread, depth, and future mid-price direction labels with
a ±theta dead-band derived strictly from the training window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


CLASSES = ("down", "flat", "up")  # encoded as 0, 1, 2


def compute_level_ofi(df: pd.DataFrame, level: int) -> pd.Series:
    """Compute single-level Order-Flow Imbalance (OFI) from consecutive snapshots."""
    bp = df[f"bid_p{level}"]
    bv = df[f"bid_v{level}"]
    ap = df[f"ask_p{level}"]
    av = df[f"ask_v{level}"]

    bp_prev = bp.shift(1)
    bv_prev = bv.shift(1)
    ap_prev = ap.shift(1)
    av_prev = av.shift(1)

    bid_flow = np.where(
        bp > bp_prev,
        bv,
        np.where(bp == bp_prev, bv - bv_prev, -bv_prev),
    )
    ask_flow = np.where(
        ap < ap_prev,
        av,
        np.where(ap == ap_prev, av - av_prev, -av_prev),
    )
    ofi = pd.Series(bid_flow - ask_flow, index=df.index, dtype=float)
    return ofi.fillna(0.0)


def build_lob_features(df: pd.DataFrame, n_levels: int = 5) -> pd.DataFrame:
    """Build causal (current/past-only) order book features for each snapshot."""
    feats = pd.DataFrame(index=df.index)

    total_bid_vol = sum(df[f"bid_v{lvl}"] for lvl in range(1, n_levels + 1))
    total_ask_vol = sum(df[f"ask_v{lvl}"] for lvl in range(1, n_levels + 1))

    # Multi-level OFI and queue imbalance
    ofi_cols = []
    for lvl in range(1, n_levels + 1):
        ofi_l = compute_level_ofi(df, lvl)
        feats[f"ofi_l{lvl}"] = ofi_l
        ofi_cols.append(f"ofi_l{lvl}")

        bv = df[f"bid_v{lvl}"]
        av = df[f"ask_v{lvl}"]
        feats[f"qi_l{lvl}"] = (bv - av) / (bv + av + 1e-9)

    feats["ofi_total"] = feats[ofi_cols].sum(axis=1)
    feats["total_bid_depth"] = total_bid_vol
    feats["total_ask_depth"] = total_ask_vol
    feats["depth_imbalance"] = (total_bid_vol - total_ask_vol) / (
        total_bid_vol + total_ask_vol + 1e-9
    )
    feats["spread"] = df["spread"]
    feats["rel_spread"] = df["spread"] / (df["mid_price"] + 1e-9)

    # Short rolling averages (causal only)
    feats["ofi_ma5"] = feats["ofi_total"].rolling(5, min_periods=1).mean()
    feats["qi_l1_ma5"] = feats["qi_l1"].rolling(5, min_periods=1).mean()
    feats["mid_ret_1"] = df["mid_price"].pct_change().fillna(0.0)
    return feats


def estimate_deadband(
    df: pd.DataFrame,
    train_end_idx: int,
    spread_mult: float = 0.25,
) -> float:
    """Estimate ±theta dead-band strictly from the training window's median spread."""
    train_spread = float(df["spread"].iloc[:train_end_idx].median())
    return max(1e-6, spread_mult * train_spread)


def make_direction_labels(
    df: pd.DataFrame,
    horizon_steps: int = 1,
    theta: float = 0.005,
) -> pd.Series:
    """Label future mid-price move over h steps: 0=down, 1=flat, 2=up.

    The last `horizon_steps` rows have no matured future mid-price and are NaN.
    """
    future_mid = df["mid_price"].shift(-horizon_steps)
    diff = future_mid - df["mid_price"]

    labels = pd.Series(np.nan, index=df.index, dtype=float)
    valid = diff.notna()
    labels.loc[valid & (diff < -theta)] = 0
    labels.loc[valid & (diff >= -theta) & (diff <= theta)] = 1
    labels.loc[valid & (diff > theta)] = 2
    return labels


if __name__ == "__main__":
    from src.data.synthetic_lob import generate_synthetic_lob

    raw = generate_synthetic_lob()
    X = build_lob_features(raw)
    theta = estimate_deadband(raw, train_end_idx=800)
    y = make_direction_labels(raw, horizon_steps=1, theta=theta).dropna().astype(int)
    print(f"Features shape: {X.shape}, theta={theta:.5f}, labels={y.value_counts().sort_index().to_dict()}")
