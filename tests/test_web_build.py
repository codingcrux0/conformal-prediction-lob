import importlib.util
import re
import shutil
from pathlib import Path

import pytest

from suretick.demo import WEB_DIR

SCRIPT = Path(__file__).parents[1] / "scripts" / "stamp_web.py"
spec = importlib.util.spec_from_file_location("stamp_web", SCRIPT)
stamp_web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stamp_web)


def _ids(web):
    html, js = (web / "index.html").read_text(), (web / "app.js").read_text()
    return (
        re.findall(r'name="suretick-build" content="([^"]+)"', html),
        set(re.findall(r"\?v=([0-9a-z]+)", html)),
        re.findall(r'const BUILD = "([^"]+)"', js),
    )


def test_the_source_files_carry_matching_placeholders():
    meta, links, js = _ids(WEB_DIR)
    assert meta == ["dev"] and js == ["dev"] and links == {"dev"}


def test_every_script_and_stylesheet_is_versioned():
    html = (WEB_DIR / "index.html").read_text()
    for name in ("style.css", "app.js", "effects.js", "contour.js", "candles.js"):
        assert f"{name}?v=dev" in html


def test_stamping_puts_one_id_everywhere_and_leaves_the_source_alone(tmp_path):
    web = tmp_path / "web"
    shutil.copytree(WEB_DIR, web)
    stamp_web.stamp(web, "a1b2c3d4e5")
    assert _ids(web) == (["a1b2c3d4e5"], {"a1b2c3d4e5"}, ["a1b2c3d4e5"])
    assert _ids(WEB_DIR)[0] == ["dev"]
    with pytest.raises(SystemExit):  # stamping twice means something is wrong
        stamp_web.stamp(web, "ffffffffff")


def test_stamping_refuses_a_bad_build_id(tmp_path):
    with pytest.raises(SystemExit):
        stamp_web.stamp(tmp_path, "dev; rm -rf /")


def test_the_page_does_not_name_its_makers():
    html = (WEB_DIR / "index.html").read_text()
    for text in ("Triple torrent", "Aditya", "Sarvesh", "Rushank", 'id="team"'):
        assert text not in html


def test_every_tab_has_a_page_and_every_link_leads_somewhere():
    html = (WEB_DIR / "index.html").read_text()
    js = (WEB_DIR / "app.js").read_text()
    tabs = re.findall(r'<button role="tab" data-v="(\w+)"', html)
    assert tabs == ["home", "live", "sim", "real", "data", "how"]  # Home first, the explainer last
    for v in tabs:
        assert f'id="v-{v}"' in html
    assert re.search(r'VIEWS = \["home", "live", "sim", "real", "data", "how"\]', js)
    for target in re.findall(r'<a [^>]*href="#(\w+)', html):
        assert target in tabs, f"a link to #{target} has no page"
    assert 'href="#home"' in html  # the brand takes you back to the landing page


def test_live_charts_are_marked_still_so_effects_never_hides_them():
    """A chart rebuilt every second must carry data-still, or the entrance effect blanks it each time."""
    effects = (WEB_DIR / "effects.js").read_text()
    assert "dataset.still" in effects
    for name in ("app.js", "candles.js"):
        assert 'dataset.still = "1"' in (WEB_DIR / name).read_text()


def test_live_page_updates_in_place_instead_of_replacing_its_charts_and_cards():
    """Replacing nodes every second flickers: the live svgs are reused, and the tiles are built once."""
    app = (WEB_DIR / "app.js").read_text()
    assert "host._svg" in app and "startTail(" in app  # the svg stays; its newest stretch grows
    assert "host._candleSvg" in (WEB_DIR / "candles.js").read_text()
    live = app[app.index("function renderLive(s)"):app.index("function renderLivePanels")]
    assert 'liveTiles").replaceChildren' not in live and "box.replaceChildren" not in live
    assert "#v-live figure.chart" in (WEB_DIR / "style.css").read_text()  # no blur on cards that change
    assert "sizes._donut" in app  # the answer-size donut is built once


def test_live_dashboard_has_three_pages_and_a_candle_chart_that_zooms_and_glides():
    html = (WEB_DIR / "index.html").read_text()
    for pane in ("dp-market", "dp-acc", "dp-graphs"):
        assert f'id="{pane}"' in html
    app = (WEB_DIR / "app.js").read_text()
    candles = (WEB_DIR / "candles.js").read_text()
    assert "onZoom: onLiveZoom" in app and "glide: Z.end == null" in app
    assert "wire(host)" in candles and "scroll.animate" in candles
    assert "first < L.count" in app  # a repeated answer cannot draw a point twice


def test_forecast_headline_style_does_not_collide_with_the_chart_triangles():
    """A forecast is drawn as <path class="call">; a CSS rule for a headline named `.call` once hid them."""
    css = (WEB_DIR / "style.css").read_text()
    assert 'class: "call"' in (WEB_DIR / "candles.js").read_text()
    assert not re.search(r"^\.call[\s:\[{]", css, re.M) and not re.search(r"[\s>]\.call[\s:\[{]", css)


def test_candle_chart_can_scroll_back_and_zoom_out_over_a_longer_history():
    html = (WEB_DIR / "index.html").read_text()
    assert 'id="priceLive"' in html  # the one button: back to the newest candle
    for gone in ("priceBack", "priceFwd", "priceZoomOut", "priceZoomIn"):
        assert gone not in html  # scrolling and zooming are by trackpad, wheel or touch only
    app = (WEB_DIR / "app.js").read_text()
    candles = (WEB_DIR / "candles.js").read_text()
    assert "out.slice(-200)" not in app  # every kept candle can be reached, not just the newest 200
    assert "HISTORY_POINTS = 4 * 3600" in app and "MAX_CANDLES = 600" in app
    assert "function panLive" in app and "Z.end" in app  # the scrolled-back window is anchored to a time
    assert "pan:" in candles and 'zone: "plot"' in candles  # a drag on the plot and a swipe both pan


def test_style_sheet_braces_balance_and_the_chart_lets_the_page_scroll_vertically():
    css = re.sub(r"/\*.*?\*/", "", (WEB_DIR / "style.css").read_text(), flags=re.S)
    depth = lowest = 0
    for ch in css:
        depth += (ch == "{") - (ch == "}")
        lowest = min(lowest, depth)
    assert depth == 0 and lowest == 0  # a stray brace once made the rule after it invalid
    # a swipe on the chart must still scroll the page
    assert not re.search(r"\.candles\s*\{[^}]*touch-action:\s*none", css)


def test_candle_chart_works_from_the_keyboard_and_with_two_fingers():
    candles = (WEB_DIR / "candles.js").read_text()
    assert "tabIndex" in candles and '"keydown"' in candles and "_pinch" in candles
    down = candles.split('host.addEventListener("pointerdown"')[1]
    assert "host._hv = null" in down  # no tip during a drag


def test_the_first_page_failing_cannot_leave_the_tabs_dead():
    app = (WEB_DIR / "app.js").read_text()
    main = app[app.index("async function main()"):]
    assert main.index('addEventListener("hashchange"') < main.index("await route()")
    for fn in ("async function loadScenario", "async function showReal"):
        body = app[app.index(fn):].split("\n}\n")[0]
        assert "state.reqId" in body and "catch" in body  # a late answer is dropped, a failed one is reported
    assert "state.live.gen" in app and "state.live.stopped" in app
