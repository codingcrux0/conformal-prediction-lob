import numpy as np

from suretick.retrain import MIN_MOVED, candidate_wins, direction_hits


def test_direction_hits_counts_only_rows_where_the_price_moved():
    move = np.array([1.0, -1.0, 0.0, 2.0, np.nan])
    p = np.full((5, 3), 1 / 3)
    p[:, 2], p[:, 0] = [0.5, 0.1, 0.5, 0.5, 0.5], [0.1, 0.5, 0.1, 0.1, 0.1]  # up, down, up, up, up
    assert direction_hits(p, move).tolist() == [True, True, True]
    assert direction_hits(p[:, [2, 1, 0]], move).tolist() == [False, False, False]  # reversed


def hits(rate: float, n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random(n) < rate


def test_a_clearly_better_candidate_wins_and_a_clearly_worse_one_does_not():
    old = hits(0.70, 8000, 1)
    better = old | (np.random.default_rng(2).random(8000) < 0.05)  # fixes 5% of the old model's misses
    worse = old & (np.random.default_rng(3).random(8000) < 0.95)
    assert candidate_wins(better, old)
    assert not candidate_wins(worse, old)
    assert not candidate_wins(old, old)  # identical: a tie is not a win


def test_noise_level_gains_and_small_samples_do_not_win():
    old = hits(0.70, 8000, 1)
    tiny_gain = old.copy()
    tiny_gain[np.flatnonzero(~old)[:6]] = True  # six more right out of 8,000
    assert not candidate_wins(tiny_gain, old)
    few = hits(0.9, MIN_MOVED - 1, 4)
    assert not candidate_wins(few, hits(0.5, MIN_MOVED - 1, 5))
    assert not candidate_wins(few, hits(0.5, MIN_MOVED + 5, 5))  # lengths differ: not comparable
