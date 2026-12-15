"""Statements the site and docs make about the system must match what the code and data say.

Each check guards a mistake that was once shipped: a wrong horizon, a "within seconds" for a switch that
takes about a minute, and detection times that differed from page to page.
"""

import json
import re
from pathlib import Path

from suretick.stream import StreamConfig

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src" / "suretick" / "web"
PAGES = [
    WEB / "index.html",
    WEB / "app.js",
    ROOT / "README.md",
    ROOT / "docs" / "DEMO.md",
    ROOT / "docs" / "LEARN.md",
]


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_the_forecast_horizon_is_one_second():
    cfg = StreamConfig()
    assert cfg.h * 0.1 == 1.0  # ten steps of 100 ms
    assert "ten seconds" not in _text(WEB / "index.html").lower()


def test_regime_memory_is_described_as_about_a_minute_not_seconds():
    cfg = StreamConfig()
    assert cfg.bank_window * 0.1 == 30  # it checks every 30 s and needs two windows of evidence
    for path in PAGES + [ROOT / "src" / "suretick" / "demo.py", WEB / "data" / "recurring_seed0.json"]:
        text = _text(path)
        assert "switch back in seconds" not in text and "switches back within seconds" not in text, path
        assert "within seconds when a regime returns" not in text, path


def test_the_recurring_demo_switches_about_a_minute_after_each_change():
    d = json.loads(_text(WEB / "data" / "recurring_seed0.json"))
    switches = [e["t"] for e in d["policies"]["regime_bank"]["events"] if e["type"] == "switch"]
    changes = [s["t"] for s in d["shifts"]]
    assert len(switches) == 2
    for sw, ch in zip(switches, [changes[1], changes[2]]):
        assert 30 <= (sw - ch) * 60 <= 90  # seconds after the market changed


def test_detection_time_is_quoted_the_same_everywhere():
    for path in [WEB / "index.html", ROOT / "docs" / "DEMO.md", ROOT / "docs" / "LEARN.md"]:
        assert "20–30 s" not in _text(path) and "20-30 s" not in _text(path), path
    assert "14–24" in _text(WEB / "index.html") and "14–18 s" not in _text(WEB / "index.html")


def test_the_latency_figure_is_called_the_99th_percentile_not_the_slowest_1_percent():
    html = _text(WEB / "index.html")
    assert "The slowest 1% of forecasts" not in html
    assert not re.search(r"\(slowest 1%\)", html)


def test_the_headline_does_not_credit_memory_with_the_coverage_promise():
    html = _text(WEB / "index.html")
    assert "Adaptive coverage alone also holds 90%" in html
    assert "ACI" in _text(ROOT / "README.md") or "Adaptive conformal only" in _text(ROOT / "README.md")


def test_every_scenario_ships_ten_saved_runs_so_the_run_button_is_instant():
    index = json.loads(_text(WEB / "data" / "index.json"))
    assert {e["scenario"] for e in index} >= {
        "both",
        "recurring",
        "covariate_only",
        "concept_only",
        "null",
        "crash",
    }
    for e in index:
        assert e["seeds"] == list(range(10)), e["scenario"]
        for s in e["seeds"]:
            d = json.loads(_text(WEB / "data" / f"{e['scenario']}_seed{s}.json"))
            assert d["scenario"] == e["scenario"] and d["seed"] == s


def test_the_crash_scenario_is_a_thin_wide_jumpy_book_then_an_aftershock_then_a_return():
    from suretick.data.synthetic import CALM, CRASH, Regime, generate, make_scenario

    assert Regime().noise_scale == 1.0  # the old scenarios are unchanged
    sc = make_scenario("crash")
    assert [label for _, label in sc.shifts()] == ["crash", "aftershock", "return"]
    book = generate(sc, seed=0)
    mid = (book.bid_px_1 + book.ask_px_1) / 2
    by = {r: g for r, g in book.groupby("regime")}
    jump = {r: float(mid[g.index].diff().std()) for r, g in by.items()}
    assert jump["crash"] > 2 * jump["calm"]  # prices jump around much more
    width = {r: float((g.ask_px_1 - g.bid_px_1).mean()) for r, g in by.items()}
    assert width["crash"] > 3 * width["calm"]
    assert by["crash"].bid_sz_1.mean() < 0.3 * by["calm"].bid_sz_1.mean()
    assert CRASH.depth_scale < CALM.depth_scale
