import numpy as np

from suretick.retrain import MIN_MOVED, Z, candidate_wins, direction_hits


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


def test_correlated_runs_do_not_fake_a_win():
    """Hits come in runs of 10 rows that go right or wrong together. The two models are equally good, so
    every win is false. Row by row (independence assumed) about a quarter of the trials 'win'; on block
    means the rate stays near the nominal 5%. ``min_gain=-1`` isolates the significance test."""
    rng = np.random.default_rng(7)
    n, trials, block_wins, row_wins = 4000, 300, 0, 0
    for _ in range(trials):
        new, old = (np.repeat(rng.random(n // 10) < 0.7, 10) for _ in range(2))
        block_wins += candidate_wins(new, old, min_gain=-1)
        d = new.astype(float) - old
        row_wins += d.mean() / (d.std(ddof=1) / np.sqrt(n)) >= Z
    assert block_wins / trials <= 0.10
    assert row_wins / trials > 0.15  # the same data would fool a test that treats rows as independent


def test_candidate_wins_takes_a_min_gain_and_needs_two_blocks():
    old = hits(0.70, 8000, 1)
    better = old | (np.random.default_rng(2).random(8000) < 0.05)
    assert candidate_wins(better, old) and not candidate_wins(better, old, min_gain=0.05)
