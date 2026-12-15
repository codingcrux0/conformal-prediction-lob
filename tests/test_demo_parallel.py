import numpy as np

from suretick import demo
from suretick.experiment import prepare_synthetic
from suretick.stream import StreamConfig

NAMES = ("static", "ks_retrain")


def _same(a, b):
    assert list(a) == list(b)
    for name in a:
        assert np.array_equal(a[name].probs, b[name].probs, equal_nan=True)
        assert np.array_equal(a[name].sets, b[name].sets)
        assert a[name].events == b[name].events


def test_running_the_policies_side_by_side_gives_the_same_answers():
    cfg = StreamConfig()
    P = prepare_synthetic("null", 3, cfg)
    one_by_one = demo.run_policies(P, NAMES, cfg, 3, workers=1)
    side_by_side = demo.run_policies(P, NAMES, cfg, 3, workers=2)
    _same(one_by_one, side_by_side)


def test_without_working_processes_the_policies_run_one_by_one(monkeypatch):
    cfg = StreamConfig()
    P = prepare_synthetic("null", 3, cfg)

    def cannot_start(*args, **kwargs):
        raise OSError("no processes here")

    monkeypatch.setattr(demo, "ProcessPoolExecutor", cannot_start)
    got = demo.run_policies(P, ("static",), cfg, 3, workers=1)
    fallback = demo.run_policies(P, NAMES, cfg, 3, workers=2)  # would use processes, cannot, carries on
    assert list(fallback) == list(NAMES)
    _same({"static": got["static"]}, {"static": fallback["static"]})
