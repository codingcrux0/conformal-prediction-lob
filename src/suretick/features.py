"""Order book features, direction labels and leakage-safe time splits.

Input: a DataFrame of snapshots with ``bid_px_i, bid_sz_i, ask_px_i, ask_sz_i`` (i = 1..L).
Every feature at row t uses rows <= t only (trailing windows), so features never peek
into the future. Labels at row t use row t + h, which is why they "mature" h rows later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DOWN, FLAT, UP = 0, 1, 2


def n_levels(book: pd.DataFrame) -> int:
    return sum(1 for c in book.columns if c.startswith("bid_px_"))


def mid_price(book: pd.DataFrame) -> pd.Series:
    return (book["bid_px_1"] + book["ask_px_1"]) / 2.0


def infer_tick(book: pd.DataFrame) -> float:
    """Price grid step: the smallest positive gap between quoted prices.

    Prices, spreads and returns are measured in ticks, not basis points. A one-tick
    spread is the same feature value at price 100.0 and at 100.7, so slow price drift
    cannot fake a "distribution shift" (in basis points it would)."""
    px = book[[c for c in book.columns if "_px_" in c]].to_numpy(dtype=float)
    gaps = np.round(np.concatenate([np.abs(np.diff(px, axis=0)).ravel(), np.abs(np.diff(px[0]))]), 10)
    gaps = gaps[gaps > 0]
    if len(gaps) == 0:
        raise ValueError("cannot infer tick size: prices never differ")
    return float(gaps.min())


def level_ofi(book: pd.DataFrame, level: int) -> pd.Series:
    """Order-flow imbalance at one level between consecutive snapshots.

    Cont, Kukanov & Stoikov (2014): bid-side gains count as buying pressure, ask-side
    gains as selling pressure. A price improvement counts the whole new queue; a price
    retreat removes the whole old queue.
    """
    bp, bs = book[f"bid_px_{level}"], book[f"bid_sz_{level}"]
    ap, as_ = book[f"ask_px_{level}"], book[f"ask_sz_{level}"]
    bp0, bs0, ap0, as0 = bp.shift(1), bs.shift(1), ap.shift(1), as_.shift(1)
    e = (bp >= bp0) * bs - (bp <= bp0) * bs0 - (ap <= ap0) * as_ + (ap >= ap0) * as0
    return e.where(bp0.notna())


def build_features(
    book: pd.DataFrame,
    h: int,
    tick: float,
    ofi_window: int = 10,
    depth_window: int = 100,
    rv_window: int = 50,
) -> pd.DataFrame:
    """Feature matrix, one row per snapshot. Early rows are NaN until windows fill.

    * ``ofi_l``: multi-level OFI summed over ``ofi_window`` steps, divided by the average
      queue size at that level (scale-free, so a thinner book alone does not move it).
    * ``qi_1``: level-1 queue imbalance, (bid - ask) / (bid + ask).
    * ``depth_imb``: the same imbalance summed over all levels.
    * ``spread_ticks``: quoted spread in ticks.
    * ``log_depth``: log of total shown volume.
    * ``ret_h_ticks``: mid-price change over the last h steps (what persistence uses).
    * ``rv_ticks``: rolling std of one-step mid changes.
    """
    L = n_levels(book)
    mid = mid_price(book)
    feats: dict[str, pd.Series] = {}
    for lvl in range(1, L + 1):
        avg_q = ((book[f"bid_sz_{lvl}"] + book[f"ask_sz_{lvl}"]) / 2).rolling(depth_window).mean()
        feats[f"ofi_{lvl}"] = level_ofi(book, lvl).rolling(ofi_window).sum() / avg_q
    b1, a1 = book["bid_sz_1"], book["ask_sz_1"]
    feats["qi_1"] = (b1 - a1) / (b1 + a1)
    bid_tot = sum(book[f"bid_sz_{i}"] for i in range(1, L + 1))
    ask_tot = sum(book[f"ask_sz_{i}"] for i in range(1, L + 1))
    feats["depth_imb"] = (bid_tot - ask_tot) / (bid_tot + ask_tot)
    feats["spread_ticks"] = (book["ask_px_1"] - book["bid_px_1"]) / tick
    feats["log_depth"] = np.log(bid_tot + ask_tot)
    feats["ret_h_ticks"] = (mid - mid.shift(h)) / tick
    feats["rv_ticks"] = (mid.diff() / tick).rolling(rv_window).std()
    return pd.DataFrame(feats, index=book.index)


def forward_move_ticks(book: pd.DataFrame, h: int, tick: float) -> pd.Series:
    """Mid-price change from t to t + h in ticks (NaN for the last h rows)."""
    mid = mid_price(book)
    return (mid.shift(-h) - mid) / tick


def theta_from_spread(spread_ticks: pd.Series | np.ndarray) -> float:
    """Dead-band: half the median training spread. Smaller moves are not tradeable."""
    return 0.5 * float(np.nanmedian(np.asarray(spread_ticks, dtype=float)))


def theta_balanced(train_moves: np.ndarray) -> float:
    """Dead-band giving roughly equal down / flat / up classes in training: the 1/3
    quantile of the absolute h-step move. Used for very liquid books (e.g. BTCUSDT),
    where the spread is almost always one tick and half a spread would make nearly
    every move "up" or "down"."""
    return float(np.nanquantile(np.abs(np.asarray(train_moves, dtype=float)), 1 / 3))


def to_class(move: np.ndarray | pd.Series, theta: float) -> np.ndarray:
    """Map moves to {0: down, 1: flat, 2: up} with a +/- theta dead-band (NaN -> -1).
    A move of exactly theta counts as flat."""
    r = np.asarray(move, dtype=float)
    y = np.full(r.shape, FLAT, dtype=np.int64)
    y[r > theta] = UP
    y[r < -theta] = DOWN
    y[np.isnan(r)] = -1
    return y


def purged_split(start: int, n_train: int, n_cal: int, embargo: int) -> tuple[slice, slice]:
    """Train window then calibration window, separated by an embargo of >= h rows.

    The last training label looks h rows ahead; the embargo keeps those future rows out
    of the calibration window so the calibration scores stay honest.
    """
    train = slice(start, start + n_train)
    cal_start = start + n_train + embargo
    return train, slice(cal_start, cal_start + n_cal)
