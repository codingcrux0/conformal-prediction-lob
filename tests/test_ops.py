import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from suretick import __version__
from suretick.demo import WEB_DIR
from suretick.ops import AuditLog, Webhook, check_webhook_url, metrics_text
from suretick.server import _Jobs, _Live, make_handler


def test_audit_log_writes_one_json_object_per_line(tmp_path):
    log = AuditLog(tmp_path / "logs", "btcusdt")
    log("point", {"s": 1.0, "mid": 100.5})
    log("event", {"s": 2.0, "type": "alarm_perf", "text": "x"})
    assert (tmp_path / "logs" / log.path.name).exists() and log.path.name.startswith("suretick-btcusdt-")
    # every line reaches the disk at once, so nothing is lost if the app dies
    assert [json.loads(x)["kind"] for x in log.path.read_text().splitlines()] == ["point", "event"]
    log.close()
    log.close()  # closing twice is fine
    log("point", {"s": 3.0})  # and a late record is ignored, not an error
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["point", "event"] and rows[0]["mid"] == 100.5 and log.lines == 2
    assert rows[1]["type"] == "alarm_perf"  # the event keeps its own type


@pytest.mark.parametrize("url", ["ftp://x.test/hook", "file:///etc/passwd", "hook", "http://"])
def test_webhook_url_must_be_plain_http(url):
    with pytest.raises(ValueError):
        check_webhook_url(url)


def test_webhook_posts_events_and_survives_a_dead_receiver():
    got = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    hook = Webhook(f"http://127.0.0.1:{httpd.server_address[1]}/hook", "btcusdt")
    hook("point", {"s": 1.0})  # points are not sent, only events
    hook("event", {"s": 5.0, "type": "alarm_perf", "text": "Error monitor alarm"})
    for _ in range(100):
        if got:
            break
        threading.Event().wait(0.05)
    httpd.shutdown()
    hook.close()
    assert len(got) == 1 and got[0]["source"] == "suretick" and got[0]["symbol"] == "btcusdt"
    assert got[0]["event"]["type"] == "alarm_perf" and got[0]["version"] == __version__

    dead = Webhook("http://127.0.0.1:9/hook", "btcusdt", timeout=0.5)  # nothing listens on port 9
    dead("event", {"type": "switch"})
    for _ in range(100):
        if dead.failed:
            break
        threading.Event().wait(0.05)
    assert dead.failed == 1 and dead.sent == 0  # counted, never raised
    dead.close()


def test_webhook_can_be_limited_to_some_event_types():
    hook = Webhook("http://127.0.0.1:9/hook", "btcusdt", kinds=("alarm_perf",))
    hook("event", {"type": "recal"})
    assert hook._q.qsize() == 0 and hook.dropped == 0
    hook.close()


def test_metrics_text_is_valid_prometheus_and_reports_a_stopped_app():
    off = metrics_text({"status": "stopped"})
    assert "suretick_up 0" in off and "suretick_coverage_ratio" not in off
    state = {
        "status": "live",
        "symbol": "btcusdt",
        "matured": 120,
        "coverage": 0.9,
        "accuracy": 0.5,
        "commit_accuracy": None,
        "abstention": 0.7,
        "skipped_messages": 2,
        "counts": {"alarm_perf": 1},
        "calls": {"made": 4, "per_hour": 900, "accuracy": 0.75},
        "coverage_by_class": [0.91, 0.88, 0.9],
        "latency_ms": {"forecast_us_p50": 16.2, "forecast_us_p99": 26.0, "mean": 0.5},
    }
    text = metrics_text(state, {"audit_lines_total": 7})
    assert "suretick_up 1" in text and 'suretick_events_total{type="alarm_perf"} 1' in text
    assert (
        'suretick_coverage_by_class_ratio{class="flat"} 0.88' in text
        and "suretick_audit_lines_total 7" in text
    )
    assert "commit_accuracy" not in text  # a missing number is left out, never printed as None
    for line in text.strip().splitlines():
        assert line.startswith("#") or len(line.rsplit(" ", 1)) == 2 and float(line.rsplit(" ", 1)[1]) >= 0
    assert text.count("# TYPE suretick_events_total") == 1


@pytest.fixture(scope="module")
def server():
    jobs = _Jobs()
    httpd = HTTPServer(("127.0.0.1", 0), make_handler(WEB_DIR, jobs, _Live()))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()
    jobs.pool.shutdown(wait=False, cancel_futures=True)


def get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path)
    r = conn.getresponse()
    return r.status, r.getheader("Content-Type"), r.read().decode()


def test_health_and_metrics_endpoints(server):
    status, _, body = get(server, "/api/health")
    assert status == 200 and json.loads(body) == {"status": "ok", "version": __version__, "live": False}
    status, ctype, body = get(server, "/api/live/metrics")
    assert status == 200 and ctype.startswith("text/plain") and "suretick_up 0" in body


def test_serve_options_reach_the_live_runner_and_are_checked(monkeypatch, capsys):
    from suretick import cli

    live = _Live(call_target=0.8, log_dir="/tmp/x", webhook="http://h.test/")
    assert live.options == {"log_dir": "/tmp/x", "webhook": "http://h.test/", "call_target": 0.8}
    assert "call_target" not in _Live().options  # not given: the engine's own default (0.75) applies
    for argv, word in (
        (["serve", "--call-target", "0.99"], "call-target"),
        (["serve", "--webhook", "ftp://h"], "webhook"),
    ):
        assert cli.main(argv) == 2 and word in capsys.readouterr().err


def test_up_is_one_only_while_a_market_is_streaming():
    for status, up in (("live", 1), ("learning", 1), ("error", 0), ("reconnecting", 0), ("stale", 0)):
        assert f"suretick_up {up}" in metrics_text({"status": status}), status


def test_webhook_close_never_blocks_on_a_full_queue():
    hook = Webhook("http://127.0.0.1:9/hook", "btcusdt")
    hook._thread.join(0)
    hook.close()  # stop the worker, then fill the queue nobody is draining
    hook._thread.join(2)
    for i in range(hook._q.maxsize):
        hook._q.put_nowait({"type": "x", "i": i})
    done = threading.Event()
    threading.Thread(target=lambda: (hook.close(), done.set()), daemon=True).start()
    assert done.wait(2), "close() blocked on a full queue"
    assert hook.dropped == 1
