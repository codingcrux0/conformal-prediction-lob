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


def test_two_class_window_gives_proper_probabilities_on_every_path():
    import json

    from suretick.live import SavedModel, model_to_dict
    from suretick.models import LightGBM

    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 4))
    y = (X[:, 0] > 0).astype(int) * 2  # classes 0 and 2 only: LightGBM then returns one column
    m = LightGBM().fit(X, y)
    row = m.predict_row(X[0])
    assert row[1] == 0 and np.isclose(row.sum(), 1) and np.allclose(row, m.predict_proba(X[:1])[0], atol=1e-9)
    saved = SavedModel(json.loads(json.dumps(model_to_dict(m))))
    p = saved.predict_proba(X)
    assert np.allclose(p.sum(1), 1) and (p[:, 1] == 0).all()
    np.testing.assert_allclose(p, m.predict_proba(X), atol=1e-9)
    np.testing.assert_allclose(saved.predict_row(X[5]), p[5], atol=1e-9)


def test_refitting_clears_the_cached_row_predictor():
    from suretick.models import LightGBM

    rng = np.random.default_rng(4)
    X = rng.normal(size=(600, 4))
    m = LightGBM().fit(X, (X[:, 0] > 0).astype(int))
    m.predict_row(X[0])
    assert m._row is not None
    m.fit(X, (X[:, 1] > 0).astype(int))
    assert m._row is None
    assert np.allclose(m.predict_row(X[0]), m.predict_proba(X[:1])[0], atol=1e-9)
