import numpy as np

from suretick.models import make_model, out_of_fold_proba


def test_every_model_returns_three_class_probabilities():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    y = (X[:, 0] > 0).astype(int) * 2  # classes 0 and 2 only: class 1 never seen
    for name in ("lightgbm", "logistic", "majority"):
        p = make_model(name).fit(X, y).predict_proba(X)
        assert p.shape == (600, 3) and np.allclose(p.sum(1), 1)
    p = make_model("persistence", ret_col=0, theta=0.5).fit(X, y).predict_proba(X)
    assert p.shape == (600, 3) and np.allclose(p.sum(1), 1)


def test_out_of_fold_predictions_cover_every_row():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 3))
    y = rng.integers(0, 3, 500)
    p = out_of_fold_proba(lambda: make_model("logistic"), X, y, k=5, embargo=10)
    assert p.shape == (500, 3) and np.isfinite(p).all()


def test_lightgbm_survives_a_single_class_window():
    X = np.random.default_rng(2).normal(size=(100, 3))
    p = make_model("lightgbm").fit(X, np.ones(100, dtype=int)).predict_proba(X)
    assert np.allclose(p[:, 1], 1.0)


def test_row_predictor_matches_booster_predict_and_falls_back_cleanly():
    from suretick.models import LightGBM, RowPredictor

    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 5))
    y = np.digitize(X[:, 0] + rng.normal(size=600), [-0.5, 0.5])
    model = LightGBM(n_estimators=20).fit(X, y)
    fast = RowPredictor(model.model_.booster_)
    slow = RowPredictor(model.model_.booster_)
    slow._fast = None  # the fallback path
    for x in X[:25]:
        expect = model.predict_proba(x[None])[0]
        np.testing.assert_allclose(fast(x), expect, atol=1e-12)
        np.testing.assert_allclose(slow(x), expect, atol=1e-12)
        np.testing.assert_allclose(model.predict_row(x), expect, atol=1e-12)
