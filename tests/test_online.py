import numpy as np
import pandas as pd

from suretick.data.synthetic import generate, make_scenario
from suretick.features import build_features
from suretick.online import OnlineFeatures


def test_online_features_match_batch_features():
    book = generate(make_scenario("both", n_steps=700), seed=4)
    batch = build_features(book, h=10, tick=0.01).to_numpy()
    online = OnlineFeatures(levels=5, h=10, tick=0.01)
    side = {
        s: book[[f"{s}_{i}" for i in range(1, 6)]].to_numpy()
        for s in ("bid_px", "bid_sz", "ask_px", "ask_sz")
    }
    rows = np.array(
        [
            online.update(side["bid_px"][t], side["bid_sz"][t], side["ask_px"][t], side["ask_sz"][t])
            for t in range(len(book))
        ]
    )
    warm = np.isfinite(batch).all(axis=1)
    assert warm[150:].all()
    np.testing.assert_allclose(rows[warm], batch[warm], rtol=1e-9, atol=1e-9)
    assert not np.isfinite(rows[:5]).all()


def test_online_features_stay_exact_across_the_periodic_rebuild_of_running_sums():
    rng = np.random.default_rng(1)
    L, n = 5, 12000  # past two REFRESH points
    px = 100 + np.cumsum(rng.choice([-0.01, 0, 0.01], size=n))
    bid_px = px[:, None] - 0.01 * np.arange(L)
    ask_px = px[:, None] + 0.01 + 0.01 * np.arange(L)
    bid_sz, ask_sz = rng.uniform(1, 9, (n, L)), rng.uniform(1, 9, (n, L))
    book = {"time": np.arange(n)}
    for i in range(L):
        book[f"bid_px_{i + 1}"], book[f"bid_sz_{i + 1}"] = bid_px[:, i], bid_sz[:, i]
        book[f"ask_px_{i + 1}"], book[f"ask_sz_{i + 1}"] = ask_px[:, i], ask_sz[:, i]
    batch = build_features(pd.DataFrame(book), h=10, tick=0.01).to_numpy()
    online = OnlineFeatures(levels=L, h=10, tick=0.01)
    rows = np.array([online.update(bid_px[t], bid_sz[t], ask_px[t], ask_sz[t]) for t in range(n)])
    warm = np.isfinite(batch).all(axis=1)
    np.testing.assert_allclose(rows[warm], batch[warm], rtol=1e-7, atol=1e-7)


def test_online_features_report_the_flow_at_the_best_five_levels():
    online = OnlineFeatures(levels=5, h=10, tick=0.01)
    px = np.array([100.0, 99.99, 99.98, 99.97, 99.96])
    sz = np.ones(5)
    online.update(px, sz, px + 0.05, sz)
    assert online.flow == 0.0  # nothing to compare with yet
    online.update(px, sz * 3, px + 0.05, sz)  # bids doubled in size at every level
    assert online.flow > 0
    online.update(px, sz * 3, px + 0.05, sz)  # unchanged book
    assert online.flow == 0.0
