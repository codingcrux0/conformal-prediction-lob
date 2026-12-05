"""Incremental features for live use: one snapshot in, one feature row out.

Gives the same numbers as ``features.build_features`` (a test checks this) but keeps
only small ring buffers, so each update costs microseconds instead of re-running pandas
over a history buffer. This is what makes the P99 <= 1 ms hot-path budget reachable.
"""

from __future__ import annotations

import numpy as np


class OnlineFeatures:
    def __init__(
        self,
        levels: int,
        h: int,
        tick: float,
        ofi_window: int = 10,
        depth_window: int = 100,
        rv_window: int = 50,
    ):
        self.L, self.h, self.tick = levels, h, tick
        self.ofi = np.full((ofi_window, levels), np.nan)
        self.queue = np.full((depth_window, levels), np.nan)
        self.mids = np.full(h + 1, np.nan)
        self.dmid = np.full(rv_window, np.nan)
        self.prev: tuple | None = None
        self.k = 0

    def update(self, bid_px, bid_sz, ask_px, ask_sz) -> np.ndarray:
        """Arrays of length ``levels`` (best level first). Returns the feature row in
        ``build_features`` column order; NaN until every window has filled."""
        bp, bs, ap, as_ = (np.asarray(a, dtype=float) for a in (bid_px, bid_sz, ask_px, ask_sz))
        k = self.k
        if self.prev is None:
            e = np.full(self.L, np.nan)
        else:
            pbp, pbs, pap, pas = self.prev
            e = (bp >= pbp) * bs - (bp <= pbp) * pbs - (ap <= pap) * as_ + (ap >= pap) * pas
        self.ofi[k % len(self.ofi)] = e
        self.queue[k % len(self.queue)] = (bs + as_) / 2
        mid = (bp[0] + ap[0]) / 2
        prev_mid = self.mids[(k - 1) % (self.h + 1)] if k else np.nan
        self.dmid[k % len(self.dmid)] = (mid - prev_mid) / self.tick
        self.mids[k % (self.h + 1)] = mid
        mid_h = self.mids[(k - self.h) % (self.h + 1)] if k >= self.h else np.nan
        self.prev, self.k = (bp, bs, ap, as_), k + 1

        bid_tot, ask_tot = bs.sum(), as_.sum()
        return np.concatenate(
            [
                self.ofi.sum(axis=0) / self.queue.mean(axis=0),
                [
                    (bs[0] - as_[0]) / (bs[0] + as_[0]),
                    (bid_tot - ask_tot) / (bid_tot + ask_tot),
                    (ap[0] - bp[0]) / self.tick,
                    np.log(bid_tot + ask_tot),
                    (mid - mid_h) / self.tick,
                    self.dmid.std(ddof=1),
                ],
            ]
        )
