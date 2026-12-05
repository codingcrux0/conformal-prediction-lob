import numpy as np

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
