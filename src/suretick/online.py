"""Incremental features for live use: one snapshot in, one feature row out.

Gives the same numbers as ``features.build_features`` (a test checks this) but keeps
only small ring buffers and running sums, so each update costs a few microseconds instead
of re-running pandas over a history buffer. This is what makes the hot-path budget reachable.
Rows before every window has filled are all NaN (``build_features`` leaves NaNs there too).
"""

from __future__ import annotations

from math import log, sqrt

import numpy as np

REFRESH = 5000  # running sums are rebuilt from the buffers this often, so rounding never builds up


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
        self.n_ofi, self.n_depth, self.n_rv = ofi_window, depth_window, rv_window
        # updates before every window has filled
        self.warm = max(ofi_window + 1, depth_window, rv_window + 1, h + 1)
        self.ofi = np.zeros((ofi_window, levels))
        self.queue = np.zeros((depth_window, levels))
        self.mids = np.zeros(h + 1)
        self.dmid = np.zeros(rv_window)
        self.ofi_sum = np.zeros(levels)
        self.queue_sum = np.zeros(levels)
        self.d1 = self.d2 = 0.0  # sum and sum of squares of the last rv_window mid changes
        self.prev: tuple | None = None
        self.k = 0
        self.flow = 0.0
        self.nan_row = np.full(levels + 6, np.nan)

    def update(self, bid_px, bid_sz, ask_px, ask_sz) -> np.ndarray:
        """Arrays of length ``levels`` (best level first). Returns the feature row in
        ``build_features`` column order; NaN until every window has filled."""
        bp, bs, ap, as_ = (np.asarray(a, dtype=float) for a in (bid_px, bid_sz, ask_px, ask_sz))
        k, L = self.k, self.L
        if self.prev is None:
            e = np.zeros(L)
        else:
            pbp, pbs, pap, pas = self.prev
            e = (bp >= pbp) * bs - (bp <= pbp) * pbs - (ap <= pap) * as_ + (ap >= pap) * pas
        q = (bs + as_) * 0.5
        mid = (bp[0] + ap[0]) * 0.5
        i_o, i_q, i_d, i_m = k % self.n_ofi, k % self.n_depth, k % self.n_rv, k % (self.h + 1)
        d = (mid - self.mids[(k - 1) % (self.h + 1)]) / self.tick if k else 0.0
        mid_h = self.mids[(k - self.h) % (self.h + 1)]
        old_d = self.dmid[i_d]
        self.ofi_sum += e - self.ofi[i_o]
        self.queue_sum += q - self.queue[i_q]
        self.d1 += d - old_d
        self.d2 += d * d - old_d * old_d
        self.ofi[i_o], self.queue[i_q], self.dmid[i_d], self.mids[i_m] = e, q, d, mid
        self.prev, self.k = (bp, bs, ap, as_), k + 1
        self.flow = float(np.abs(e[:5]).sum())  # size added or taken at the best five levels this step
        if self.k % REFRESH == 0:
            self.ofi_sum, self.queue_sum = self.ofi.sum(axis=0), self.queue.sum(axis=0)
            self.d1, self.d2 = float(self.dmid.sum()), float(self.dmid @ self.dmid)
        if self.k < self.warm:
            return self.nan_row.copy()

        bid_tot, ask_tot = float(bs.sum()), float(as_.sum())
        out = np.empty(L + 6)
        out[:L] = self.ofi_sum * self.n_depth / self.queue_sum
        n = self.n_rv
        out[L:] = (
            (bs[0] - as_[0]) / (bs[0] + as_[0]),
            (bid_tot - ask_tot) / (bid_tot + ask_tot),
            (ap[0] - bp[0]) / self.tick,
            log(bid_tot + ask_tot),
            (mid - mid_h) / self.tick,
            sqrt(max(self.d2 - self.d1 * self.d1 / n, 0.0) / (n - 1)),
        )
        return out
