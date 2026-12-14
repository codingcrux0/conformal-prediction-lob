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


def test_event_windows_lists_the_events_shocks_and_calm_stretches(monkeypatch, tmp_path):
    first, last = realdata.utc("2026-12-02T17:00Z"), realdata.utc("2026-12-06T00:00Z")
    rules = {
        "symbol": "btcusdt",
        "scheduled": [
            {"name": "inside", "time": "2026-12-03T13:30:00Z"},
            {"name": "outside", "time": "2027-01-01T00:00:00Z"},  # not recorded
        ],
        "shock_screen": {"vol_ratio": 4.0, "lookback_h": 6, "min_separation_h": 2},
    }
    monkeypatch.setattr(realdata, "recorded_range", lambda root, symbol: (first, last))
    monkeypatch.setattr(realdata, "load_book", lambda *a, **k: None)
    monkeypatch.setattr(realdata, "find_shocks", lambda *a, **k: [realdata.utc("2026-12-04T05:00Z")])

    windows = realdata.event_windows(tmp_path, rules, calm=2)
    kinds = [kind for _, kind, _ in windows]
    assert [n for _, k, n in windows if k == "scheduled"] == ["inside"]
    assert kinds.count("shock") == 1 and kinds.count("calm") == 2
    busy = [c for c, k, _ in windows if k != "calm"]
    for c, k, _ in windows:
        if k == "calm":  # calm windows keep well away from every event
            assert all(abs(c - b) > pd.Timedelta(hours=3) for b in busy)
    assert [k for _, k, _ in realdata.event_windows(tmp_path, rules, shocks=False)] == ["scheduled"]
    (custom,) = realdata.event_windows(tmp_path, rules, center="2026-12-03T10:00:00Z")
    assert custom == (realdata.utc("2026-12-03T10:00:00Z"), "event", "custom")
