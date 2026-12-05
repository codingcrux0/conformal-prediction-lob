import numpy as np

from suretick.experiment import prepare_synthetic
from suretick.models import make_model
from suretick.stream import StreamConfig


def test_covariate_shift_is_harmless_and_concept_shift_is_harmful():
    cfg = StreamConfig()
    P = prepare_synthetic("both", seed=3, cfg=cfg)
    m = make_model("lightgbm", seed=0).fit(P.X[P.train], P.y[P.train])
    at = {n: s for s, n in P.shifts}

    def acc(lo, hi):
        return float(np.mean(m.predict_proba(P.X[lo:hi]).argmax(1) == P.y[lo:hi]))

    calm = acc(P.start, at["covariate"])
    cov = acc(at["covariate"], at["concept"])
    con = acc(at["concept"], len(P.y) - cfg.h)
    assert abs(calm - cov) < 0.05
    assert con < calm - 0.2


def test_generator_is_reproducible():
    a = prepare_synthetic("null", seed=7, cfg=StreamConfig())
    b = prepare_synthetic("null", seed=7, cfg=StreamConfig())
    assert np.array_equal(a.X[a.train], b.X[b.train]) and np.array_equal(a.y, b.y)
