import numpy as np

from suretick.metrics import quote_value, rolling
from suretick.stream import StreamResult


def _result(sets, probs):
    n = len(sets)
    return StreamResult(
        policy="x",
        start=0,
        end=n,
        y=np.zeros(n, dtype=int),
        probs=np.array(probs, dtype=float),
        sets=np.array(sets, dtype=bool),
        abstain=np.zeros(n, dtype=bool),
        alpha_t=np.zeros(n),
    )


def test_quote_value_pulls_the_side_the_price_is_about_to_hit():
    # step 0: confident UP, price rises 3 ticks, half spread 1 -> value 3 - 1 = +2
    # step 1: confident DOWN, price rises 3 ticks -> -3 - 1 = -4 (wrong side)
    # step 2: not sure ({down, up}); the top class is flat -> neither policy acts, value 0
    sets = [[0, 0, 1], [1, 0, 0], [1, 0, 1]]
    probs = [[0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.3, 0.4, 0.3]]
    res = _result(sets, probs)
    v_sets, v_argmax = quote_value(res, np.arange(3), np.array([3.0, 3.0, 3.0]), np.ones(3))
    assert np.isclose(v_sets, (2 - 4 + 0) / 3)
    assert np.isclose(v_argmax, (2 - 4 + 0) / 3)


def test_rolling_mean():
    out = rolling(np.arange(6, dtype=float), 3)
    assert np.isnan(out[:2]).all() and list(out[2:]) == [1.0, 2.0, 3.0, 4.0]
