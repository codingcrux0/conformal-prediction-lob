import numpy as np
import pandas as pd

from suretick.data.synthetic import generate, make_scenario
from suretick.features import (
    DOWN,
    FLAT,
    UP,
    build_features,
    infer_tick,
    level_ofi,
    purged_split,
    to_class,
)


def book_two_rows(bp, bs, ap, as_):
    return pd.DataFrame({"bid_px_1": bp, "bid_sz_1": bs, "ask_px_1": ap, "ask_sz_1": as_})


def test_ofi_matches_cont_kukanov_stoikov_cases():
    # Same prices: OFI = change in bid size - change in ask size.
    b = book_two_rows([10.0, 10.0], [5, 8], [10.1, 10.1], [4, 6])
    assert level_ofi(b, 1).iloc[1] == (8 - 5) - (6 - 4)
    # Bid price improves: whole new bid queue counts; ask unchanged.
    b = book_two_rows([10.0, 10.05], [5, 3], [10.1, 10.1], [4, 4])
    assert level_ofi(b, 1).iloc[1] == 3
    # Bid price drops: the whole old bid queue is removed.
    b = book_two_rows([10.0, 9.95], [5, 3], [10.1, 10.1], [4, 4])
    assert level_ofi(b, 1).iloc[1] == -5
    assert np.isnan(level_ofi(b, 1).iloc[0])


def test_infer_tick_on_synthetic_grid():
    book = generate(make_scenario("null", n_steps=500), seed=0)
    assert abs(infer_tick(book) - 0.01) < 1e-12


def test_dead_band_labels():
    y = to_class(np.array([-2.0, -0.5, 0.0, 0.5, 2.0, np.nan]), theta=0.5)
    assert list(y) == [DOWN, FLAT, FLAT, FLAT, UP, -1]


def test_features_never_use_the_future():
    book = generate(make_scenario("null", n_steps=800), seed=1)
    f1 = build_features(book, h=10, tick=0.01)
    changed = book.copy()
    cols = [c for c in book.columns if "_sz_" in c or "_px_" in c]
    changed.loc[600:, cols] = changed.loc[600:, cols] * 1.5  # tamper with rows >= 600
    f2 = build_features(changed, h=10, tick=0.01)
    pd.testing.assert_frame_equal(f1.iloc[:600], f2.iloc[:600])


def test_purged_split_leaves_an_embargo():
    train, cal = purged_split(start=100, n_train=1000, n_cal=300, embargo=10)
    assert cal.start - train.stop == 10
    assert (train.stop - train.start, cal.stop - cal.start) == (1000, 300)
