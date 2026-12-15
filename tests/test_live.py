import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from suretick.conformal import CommitControl
from suretick.data.synthetic import generate, make_scenario
from suretick.live import (
    WARN_SECONDS,
    LiveEngine,
    SavedModel,
    build_live_model,
    infer_tick_from_levels,
    load_live_model,
    model_to_dict,
    save_live_model,
)
from suretick.models import make_model
from suretick.stream import StreamConfig

FAST = replace(StreamConfig(), n_perm=200)  # cheaper KS thresholds; same logic


def sides(book):
    names = ("bid_px", "bid_sz", "ask_px", "ask_sz")
    return [book[[f"{s}_{i}" for i in range(1, 6)]].to_numpy() for s in names]


def test_saved_model_predicts_like_the_trained_one():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 6))
    y = (X[:, 0] > 0.3).astype(int) + (X[:, 1] > 0).astype(int)
    model = make_model("lightgbm").fit(X, y)
    saved = SavedModel(json.loads(json.dumps(model_to_dict(model))))
    np.testing.assert_allclose(saved.predict_proba(X[:50]), model.predict_proba(X[:50]), atol=1e-9)


@pytest.fixture(scope="module")
def replay():
    """A harmful shift at step 9,000, replayed snapshot by snapshot through the live engine."""
    book = generate(make_scenario("concept_only", n_steps=17_000), seed=3)
    cut = {"concept_only": 9_000}
    eng = LiveEngine(tick=0.01, cfg=FAST, background=False, warmup=(3000, 1000))
    seen = {}
    bp, bs, ap, as_ = sides(book)
    for t in range(len(book)):
        eng.step(bp[t], bs[t], ap[t], as_[t])
        if t in (4000, 8999, 16999):
            seen[t] = eng.snapshot()
        if t == 6000:  # no label may exist before it has matured (h steps after its forecast)
            seen["unmatured"] = eng.y[eng._i(t - eng.cfg.h + 1) : eng._i(t + 1)].copy()
    return eng, seen, cut


def test_live_engine_learns_then_forecasts(replay):
    eng, seen, _ = replay
    assert seen[4000]["learning"] or seen[4000]["model"] == "Learned from this stream"
    calm = seen[8999]
    assert not calm["learning"] and calm["matured"] > 3000
    assert 0.85 <= calm["coverage"] <= 0.95
    assert calm["forecast"]["probs"] and abs(sum(calm["forecast"]["probs"]) - 1) < 1e-6
    json.dumps(seen[16999])  # the page receives this as JSON


def test_live_engine_reports_the_detail_panels(replay):
    eng, seen, _ = replay
    s = seen[8999]
    assert np.sum(s["confusion"]) == s["matured"] == sum(s["set_sizes"])
    assert s["book"]["bids"][0][0] < s["book"]["asks"][0][0] and len(s["book"]["bids"]) == 5
    assert 0 < s["latency_ms"]["mean"] <= s["latency_ms"]["p99"]
    assert 0 < s["latency_ms"]["forecast_us_p50"] <= s["latency_ms"]["forecast_us_p99"]
    assert 0.5 < s["direction_accuracy"] <= 1  # up vs down, when the price moved
    assert s["monitors"]["cusum_limit"] > 0 and s["monitors"]["calibration_size"] > 0
    point = eng.series[-1]
    assert {"abst", "size", "spread", "imb", "cusum", "ks"} <= set(point)


def test_live_points_carry_the_second_price_range(replay):
    eng, _, _ = replay
    ranged = [p for p in eng.series if "h" in p]
    assert len(ranged) > 100
    assert all(p["l"] <= p["o"] <= p["h"] and p["l"] <= p["mid"] <= p["h"] for p in ranged)
    mixed = [p["mix"] for p in eng.series if p.get("mix")]
    assert mixed and all(len(m) == 4 and abs(sum(m) - 1) < 0.01 for m in mixed)
    assert any(p["h"] > p["l"] for p in ranged)  # a one-second candle can have a real body and wicks


def test_live_engine_never_sees_unmatured_labels(replay):
    _, seen, _ = replay
    assert (seen["unmatured"] == -1).all()


def test_live_engine_reacts_to_a_harmful_shift(replay):
    eng, seen, cut = replay
    shift_s = cut["concept_only"] * 0.1
    after = [e for e in eng.events if e["s"] >= shift_s]
    assert any(e["type"] == "alarm_perf" for e in after)
    assert any(e["type"] in ("refit_new", "switch") for e in after)
    assert seen[16999]["coverage"] > 0.85  # the promise survives the shift on average


def test_shipped_model_round_trip(tmp_path):
    book = generate(make_scenario("null", n_steps=9000), seed=5)
    book["time"] = np.arange(len(book))  # stand-in for recorded timestamps
    art = build_live_model(book, "testusdt", FAST, n_train=5000, n_cal=2000)
    save_live_model(art, tmp_path / "testusdt.json.gz")
    loaded = load_live_model("testusdt", tmp_path)
    eng = LiveEngine.from_saved(loaded, background=False)
    bp, bs, ap, as_ = sides(book)
    for t in range(300):
        eng.step(bp[t], bs[t], ap[t], as_[t])
    s = eng.snapshot()
    assert not s["learning"] and s["forecast"] is not None and s["model"].startswith("Shipped model")
    assert load_live_model("nosuchusdt", tmp_path) is None


def test_tick_from_one_snapshot():
    assert infer_tick_from_levels(np.array([100.01, 100.0, 99.99, 100.03, 100.05])) == pytest.approx(0.01)


BAD_MESSAGES = [
    '{"stream": "btcusdt@depth20@100ms", "data": {"bids": [], "asks": []}}',  # no lastUpdateId
    '{"stream": "btcusdt@depth20@100ms", "data": {"lastUpdateId": 1}}',  # no book
    '{"result": null, "id": 1}',  # a control reply, not market data
    '{"error": {"code": 0, "msg": "x"}}',
    "not json",
    '{"stream": "btcusdt@depth20@100ms", "data": null}',
    '{"stream": "btcusdt@depth20@100ms", "data": {"bids": [["1"]], "asks": [["2"]]}}',
]
GOOD_MESSAGE = json.dumps(
    {
        "stream": "btcusdt@depth20@100ms",
        "data": {
            "lastUpdateId": 7,
            "bids": [[str(100 - i), "1.5"] for i in range(20)],
            "asks": [[str(101 + i), "2.5"] for i in range(20)],
        },
    }
)


@pytest.mark.parametrize("raw", BAD_MESSAGES)
def test_live_and_recorder_skip_messages_without_book_data(raw):
    # 8 Dec 2026: one such message stopped the recorder and a two-day live session.
    from suretick.live import parse_depth

    assert parse_depth(raw) is None
    assert _recorder().to_line(raw, 0) is None


def test_live_and_recorder_read_a_normal_message():
    from suretick.live import parse_depth

    bp, bs, ap, as_ = parse_depth(GOOD_MESSAGE)
    assert bp[0] == 100 and ap[0] == 101 and len(bp) == len(ap) == 5
    sym, line = _recorder().to_line(GOOD_MESSAGE, 123)
    assert sym == "btcusdt" and json.loads(line)["u"] == 7 and json.loads(line)["r"] == 123


def _recorder():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "collect_binance.py"
    spec = importlib.util.spec_from_file_location("collect_binance", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_tries_other_feed_addresses_when_one_is_blocked():
    from suretick.live import FEED_URL, LiveRunner

    r = LiveRunner("btcusdt")
    assert r.urls[0] == FEED_URL.format(symbol="btcusdt")
    assert len(r.urls) >= 3 and len(set(r.urls)) == len(r.urls)
    custom = LiveRunner("btcusdt", url="wss://example.test/{symbol}")
    assert len(custom.urls) == 1  # a custom address is used alone


def test_live_points_carry_book_activity_and_run_without_gaps(replay):
    eng, _, _ = replay
    pts = list(eng.series)
    assert all(p["act"] >= 0 for p in pts) and any(p["act"] > 0 for p in pts)
    # one point per second, none missing
    assert all(abs(b["s"] - a["s"] - 1) < 1e-6 for a, b in zip(pts, pts[1:]))


def test_directional_calls_are_reported_and_consistent(replay):
    eng, seen, _ = replay
    c = eng.snapshot()["calls"]
    assert c["target"] == 0.75 and c["made"] == eng.n_calls
    if c["made"]:
        assert 0 <= c["accuracy"] <= c["accuracy_when_moved"] <= 1  # leaving flat outcomes out only helps
        assert abs((1 - c["share_flat"]) - eng.n_calls_moved / eng.n_calls) < 1e-3
        assert c["per_hour"] > 0
    cov = eng.snapshot()["coverage_by_class"]
    assert len(cov) == 3 and all(v is None or 0 <= v <= 1 for v in cov)
    assert int(eng.cov_by_class[:, 1].sum()) == eng.n  # each checked forecast is counted once
    call = seen[8999]["forecast"]["call"]
    assert call in (None, "up", "down")


def test_a_higher_call_target_gives_a_stricter_rule():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.34, 0.9, 6000)
    right = rng.uniform(size=6000) < conf  # a model whose confidence is honest
    lam = {}
    for target in (0.6, 0.85):
        ctl = CommitControl(target=target)
        for c, ok in zip(conf, right):
            ctl.update(float(c), bool(ok), False)
        ctl.refresh()
        lam[target] = ctl.lam
    assert lam[0.85] > lam[0.6]  # the threshold on confidence rises with the target


def test_sinks_hear_every_point_and_event_and_a_broken_one_is_dropped():
    book = generate(make_scenario("concept_only", n_steps=5_000), seed=3)
    eng = LiveEngine(tick=0.01, cfg=FAST, background=False, warmup=(3000, 1000))
    heard, calls = [], {"bad": 0}

    def bad(kind, record):
        calls["bad"] += 1
        raise RuntimeError("receiver is down")

    eng.sinks += [lambda kind, record: heard.append(kind), bad]
    bp, bs, ap, as_ = sides(book)
    for t in range(len(book)):
        eng.step(bp[t], bs[t], ap[t], as_[t])
    assert heard.count("point") == eng.series_count and "event" in heard
    assert calls["bad"] == 1 and len(eng.sinks) == 1  # dropped after its first failure, the stream went on


def test_a_failing_step_is_shown_on_the_page_and_ends_the_ticker():
    import asyncio
    import time

    from suretick.live import LiveRunner

    class Broken:
        head = None

        def step(self, *book):
            raise RuntimeError("boom")

    r = LiveRunner("btcusdt")
    r.engine, r.latest, r.last_msg = Broken(), (1, 2, 3, 4), time.monotonic() + 1e6
    asyncio.run(asyncio.wait_for(r._tick(), 5))  # returns instead of running (or dying silently) forever
    assert r.status == "error" and r.message == "Forecasting stopped: boom"


def test_a_failed_first_training_is_retried_slowly_not_every_step(monkeypatch):
    import suretick.live as live

    calls = []

    def broken_fit_head(*a, **k):
        calls.append(1)
        raise RuntimeError("no model today")

    monkeypatch.setattr(live, "fit_head", broken_fit_head)
    book = generate(make_scenario("null", n_steps=4500), seed=1)
    eng = LiveEngine(tick=0.01, cfg=FAST, background=False, warmup=(1000, 500))
    bp, bs, ap, as_ = sides(book)
    for t in range(len(book)):
        eng.step(bp[t], bs[t], ap[t], as_[t])
    assert eng.head is None and 2 <= len(calls) <= 8  # it was one attempt per step before the fix
    assert eng.counts["error"] == len(calls)


def test_warm_up_waits_if_compaction_moved_past_the_training_window():
    eng = LiveEngine(tick=0.01, cfg=FAST, background=False, warmup=(1000, 500))
    eng.first_valid, eng.base = 10, 500
    eng._maybe_warm_up(10_000)
    assert eng.job is None and not eng.events


def test_an_unwritable_log_folder_is_reported_and_the_engine_still_starts(tmp_path):
    from suretick.live import LiveRunner

    blocker = tmp_path / "afile"
    blocker.write_text("x")
    r = LiveRunner("nosuchusdt", log_dir=str(blocker))
    r._make_engine(np.array([100.01, 100.0, 99.99, 100.03, 100.05]))
    assert r.engine is not None and r.audit is None and r.engine.sinks == []
    assert "Cannot open the log folder" in r.note


def test_shipped_model_name_keeps_its_date_and_saving_leaves_no_temp_file(tmp_path):
    book = generate(make_scenario("null", n_steps=9000), seed=5)
    book["time"] = pd.date_range("2026-03-05 10:00", periods=len(book), freq="100ms")
    art = build_live_model(book, "testusdt", FAST, n_train=5000, n_cal=2000)
    path = tmp_path / "models" / "testusdt.json.gz"
    save_live_model(art, path)
    assert sorted(p.name for p in path.parent.iterdir()) == ["testusdt.json.gz"]  # no temp file left
    assert load_live_model("testusdt", path.parent)["symbol"] == "testusdt"  # a complete, valid gzip
    assert LiveEngine.from_saved(art, background=False).head["name"] == "Shipped model (trained 5 Mar 2026)"


def test_a_failed_save_keeps_the_old_file_and_cleans_up(tmp_path):
    path = tmp_path / "m.json.gz"
    save_live_model({"v": 1}, path)
    with pytest.raises(TypeError):
        save_live_model({"v": object()}, path)  # cannot be written as JSON, partway through
    assert load_live_model("m", tmp_path) == {"v": 1}  # the old file is intact
    assert [p.name for p in tmp_path.iterdir()] == ["m.json.gz"]


def test_a_market_change_warning_appears_then_clears():
    eng = LiveEngine(tick=0.01, cfg=FAST, background=False, warmup=(1000, 500))
    assert eng.snapshot()["warning"] is None
    eng.t = 1000
    eng._event(eng.t, "alarm_feature", "Input monitor alarm: the order book looks different")
    w = eng.snapshot()["warning"]
    assert w["level"] == "watch" and "different" in w["title"] and w["age_s"] == 0
    eng.t += round(WARN_SECONDS / 0.1) + 10  # two minutes later it is old news
    assert eng.snapshot()["warning"] is None


def test_an_error_alarm_is_a_warning_until_the_retraining_it_set_off_ends():
    eng = LiveEngine(tick=0.01, cfg=FAST, background=False, warmup=(1000, 500))
    eng.t = 1000
    eng._event(eng.t, "alarm_perf", "Error monitor alarm: the model got worse")
    eng.t += round(WARN_SECONDS / 0.1) + 10
    assert eng.snapshot()["warning"] is None  # nothing is retraining: it has gone quiet
    eng.job = (object(), {})  # a retraining is still running
    w = eng.snapshot()["warning"]
    assert w["level"] == "alert" and "getting worse" in w["title"]
    eng.job = None
    eng._event(eng.t, "refit_new", "Retrained and adopted the new model")  # the recovery replaces the alarm
    w = eng.snapshot()["warning"]
    assert w["level"] == "ok" and w["title"].startswith("Adapted")


def test_a_forecast_triangle_is_faded_by_the_same_rule_as_the_forecast_card(replay):
    """One meaning of "not sure" on the Live page: the card, the chart marks and the share chart agree."""
    from suretick.live import STEP_SECONDS

    eng, _, _ = replay
    last = eng.last_call
    j = eng._i(round(last["fs"] / STEP_SECONDS))
    assert last["fsure"] == int(not eng.abstain[j])
