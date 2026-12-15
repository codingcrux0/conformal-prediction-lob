import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from suretick import __version__
from suretick.demo import DATA_DIR, SCENARIOS, WEB_DIR, build_payload
from suretick.server import _Jobs, make_handler


@pytest.fixture(scope="module")
def server():
    jobs = _Jobs()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(WEB_DIR, jobs))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()
    jobs.pool.shutdown(wait=False, cancel_futures=True)


def request(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body)  # path is sent as is: no client-side normalisation
    resp = conn.getresponse()
    return resp.status, resp.read()


def test_app_pages_and_status(server):
    status, body = request(server, "GET", "/")
    assert status == 200 and b"suretick" in body
    for asset in ("/style.css", "/app.js", "/data/index.json"):
        assert request(server, "GET", asset)[0] == 200
    status, body = request(server, "GET", "/api/status")
    info = json.loads(body)
    assert status == 200 and info["live"] is True
    assert info["version"] == __version__ and info["update"] is None  # no update check in the test server
    assert info["update_command"].endswith("-m pip install -U suretick")  # works on every system
    scripts = ("/effects.js", "/contour.js", "/candles.js")
    for asset in (*scripts, "/fonts/inter-latin.woff2", "/fonts/jetbrains-mono-latin.woff2"):
        assert request(server, "GET", asset)[0] == 200
    assert json.loads(request(server, "GET", "/api/job")[1])["state"] == "idle"


@pytest.mark.parametrize(
    "path", ["/../pyproject.toml", "/..%2fpyproject.toml", "/data/../../cli.py", "/nope"]
)
def test_server_refuses_to_leave_the_web_folder(server, path):
    assert request(server, "GET", path)[0] == 404


@pytest.mark.parametrize(
    "query", ["scenario=../etc&seed=1", "scenario=null&seed=abc", "scenario=null&seed=99999", "seed=1"]
)
def test_run_endpoint_validates_input(server, query):
    assert request(server, "POST", f"/api/run?{query}")[0] == 400


def test_shipped_demo_data_is_complete_and_consistent():
    index = json.loads((DATA_DIR / "index.json").read_text())
    assert {i["scenario"] for i in index} == set(SCENARIOS)
    for name in SCENARIOS:
        d = json.loads((DATA_DIR / f"{name}_seed0.json").read_text())
        n = len(d["x"])
        assert set(d["policies"]) == {"regime_bank", "shift_aware", "ks_retrain", "static"}
        for p in d["policies"].values():
            assert len(p["accuracy"]) == len(p["coverage"]) == len(p["value"]) == n
            assert "all.coverage" in p["summary"] and "all.value" in p["summary"]
        check_trust(d["trust"], n)
        check_price(d, n)


def check_trust(t: dict, n: int) -> None:
    """The trust-layer series the page draws: three cumulative lines and a state per point."""
    assert set(t["ways"]) == {"every", "commit", "trust"} == set(t["total"])
    assert all(len(v) == n for v in t["ways"].values()) and len(t["state"]) == n
    assert set(t["state"]) <= {0, 1, 2}
    assert all(e["type"] in ("stand_down", "adapted", "recovered") for e in t["events"])


def check_price(d: dict, n: int) -> None:
    """The price candles and per-policy forecasts the page draws on the market chart."""
    px = d["price"]
    assert set(px) == set("ohlc") and all(len(v) == n for v in px.values())
    for o, h, lo, c in zip(*(px[k] for k in "ohlc")):
        assert lo <= min(o, c) and max(o, c) <= h  # a candle's wicks contain its body
    for p in d["policies"].values():
        assert len(p["call"]) == len(p["hit"]) == len(p["sure"]) == n
        assert set(p["call"]) <= {-1, 0, 1} and set(p["hit"]) <= {0, 1} and set(p["sure"]) <= {0, 1}


def test_build_payload_schema():
    d = build_payload("null", seed=0, policies=("static",))
    n = len(d["x"])
    s = d["policies"]["static"]
    assert d["scenario"] == "null" and d["shifts"] == [] and n > 100
    assert len(s["accuracy"]) == len(s["coverage"]) == len(s["value"]) == n
    assert 0.8 < s["summary"]["all.coverage"] < 0.97
    check_trust(d["trust"], n)
    check_price(d, n)
    json.dumps(d, allow_nan=False)  # strict JSON: a NaN would break the browser


def test_shipped_real_market_data_is_consistent():
    index = json.loads((DATA_DIR / "real_index.json").read_text())
    for w in index:
        d = json.loads((DATA_DIR / f"real_{w['id']}.json").read_text())
        assert d["scenario"] == "real" and len(d["x"]) > 100
        assert set(d["policies"]) == {"regime_bank", "shift_aware", "ks_retrain", "static"}
        assert (w["kind"] == "event") == bool(d["shifts"])
        check_trust(d["trust"], len(d["x"]))
        check_price(d, len(d["x"]))


def test_sample_csv_download(server):
    status, body = request(server, "GET", "/api/sample.csv")
    assert status == 200 and body.startswith(b"ts,bid_px_1")


@pytest.mark.parametrize(
    "path, body",
    [
        ("/api/analyze", b"price,size\n1,2\n"),  # wrong columns: refused at once
        ("/api/analyze?step=-1", b"x"),
        ("/api/analyze?step=abc", b"x"),
        ("/api/analyze", b""),
    ],
)
def test_analyze_endpoint_validates_input(server, path, body):
    assert request(server, "POST", path, body)[0] in (400, 413)


def test_live_endpoints_validate_and_report(server):
    assert request(server, "POST", "/api/live/start?symbol=../../etc")[0] == 400
    assert request(server, "POST", "/api/live/start?symbol=fakeusdt")[0] == 400
    status, body = request(server, "GET", "/api/live/state")
    assert status == 200 and json.loads(body)["status"] == "stopped"
    assert request(server, "GET", "/api/live/state?since=x")[0] == 400
    assert request(server, "GET", "/api/live/export.csv")[0] == 404  # nothing running yet
    status, body = request(server, "GET", "/api/status")
    assert "btcusdt" in json.loads(body)["symbols"]


def test_busy_port_moves_on_when_default_and_explains_when_chosen():
    import socket

    from suretick.server import bind

    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    port = taken.getsockname()[1]
    try:
        httpd = bind("127.0.0.1", port, BaseHTTPRequestHandler, fallback=True)
        assert httpd.server_address[1] != port
        httpd.server_close()
        with pytest.raises(SystemExit, match="already in use"):
            bind("127.0.0.1", port, BaseHTTPRequestHandler, fallback=False)
    finally:
        taken.close()
