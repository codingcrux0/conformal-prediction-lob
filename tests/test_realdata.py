import pandas as pd

from suretick import realdata
from suretick.data.synthetic import generate, make_scenario
from suretick.stream import StreamConfig

RULES = {
    "window": {"train_min": 10, "cal_min": 4, "pre_live_min": 3, "post_min": 3, "max_gap_share": 0.01},
    "theta_rule": "balanced",
}


def test_event_lands_at_its_own_time_in_the_window(monkeypatch):
    # pandas 3 keeps times in microseconds; comparing them with Timestamp.value
    # (nanoseconds) once placed every real event after the end of its window.
    center = pd.Timestamp("2026-12-06T09:53Z")
    start, end = realdata.window_bounds(center, RULES)
    n = int((end - start) / pd.Timedelta(milliseconds=100))
    book = generate(make_scenario("null", n_steps=n), seed=0).drop(columns=["regime"])
    book["time"] = pd.to_datetime(start.value // 1_000_000 + 100 * pd.RangeIndex(n), unit="ms", utc=True)
    book["gap"] = False
    monkeypatch.setattr(realdata, "load_book", lambda *a, **k: book)

    P = realdata.prepare_window(None, "btcusdt", center, RULES, StreamConfig(), "event")
    ((at, name),) = P.shifts
    assert name == "event" and book["time"].iloc[at] == center
    assert P.start < at < len(P.y)  # inside the live part, so the event minutes are measured
