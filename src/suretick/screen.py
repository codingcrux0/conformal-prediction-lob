"""Shock screen: find unscheduled volatility bursts in a recorded book (real tier)."""

from __future__ import annotations

import pandas as pd

from .features import mid_price


def find_shocks(
    book: pd.DataFrame,
    vol_ratio: float,
    lookback_h: float,
    min_separation_h: float,
    exclude: list[pd.Timestamp] = (),
) -> list[pd.Timestamp]:
    """Minutes whose 60-s realised volatility exceeds ``vol_ratio`` x the trailing median.

    ``book`` needs a UTC ``time`` column. Shocks within ``min_separation_h`` of an earlier
    shock or of a time in ``exclude`` (the scheduled events) are dropped."""
    mid = pd.Series(mid_price(book).to_numpy(), index=book["time"]).resample("1s").last().ffill()
    ret = mid.pipe(lambda m: m.diff() / m.shift(1))
    rv = (ret**2).rolling("60s").sum().pow(0.5).resample("1min").last()
    base = rv.rolling(f"{int(lookback_h * 60)}min", min_periods=int(lookback_h * 30)).median().shift(1)
    hits = rv[(rv > vol_ratio * base) & base.notna()].index
    sep = pd.Timedelta(hours=min_separation_h)
    taken = [pd.Timestamp(t) for t in exclude]
    out = []
    for t in hits:
        if all(abs(t - s) >= sep for s in taken):
            out.append(t)
            taken.append(t)
    return out
