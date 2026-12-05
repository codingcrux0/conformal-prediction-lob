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
