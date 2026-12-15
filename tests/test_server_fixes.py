import http.client
import json
import os
import signal
import socket
import threading
import time

import pytest

from suretick import server
from suretick.demo import WEB_DIR
from suretick.server import _Jobs, _Server, make_handler


@pytest.fixture(scope="module")
def local():
    jobs = _Jobs()
    httpd = _Server(("127.0.0.1", 0), make_handler(WEB_DIR, jobs))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], jobs
    httpd.shutdown()
    httpd.server_close()
    jobs.pool.shutdown(wait=False, cancel_futures=True)


def call(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    return resp.status, resp.read(), resp.getheader("Content-Type")


def raw(port, data: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(data)
        out = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                return out
            out += chunk


def test_a_crashed_worker_does_not_break_later_jobs():
    jobs = _Jobs()
    try:
        assert jobs.submit({"kind": "crash"}, os._exit, 1)
        deadline = time.time() + 30
        while jobs.future is not None and not jobs.future.done() and time.time() < deadline:
            time.sleep(0.05)
        assert jobs.state()["state"] == "error"
        assert jobs.submit({"kind": "again"}, abs, -3)  # the pool was replaced
        assert jobs.future.result(timeout=30) == 3 and jobs.info == {"kind": "again"}
    finally:
        jobs.pool.shutdown(wait=False, cancel_futures=True)


def test_a_foreign_host_is_refused(local):
    port, _ = local
    assert call(port, "GET", "/api/status")[0] == 200
    for host in (f"localhost:{port}", f"[::1]:{port}", "127.0.0.1", "LOCALHOST"):
        assert call(port, "GET", "/api/health", {"Host": host})[0] == 200
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1.evil.example", "[::2]:80"):
        status, body, _ = call(port, "GET", "/api/status", {"Host": host})
        assert status == 403 and "error" in json.loads(body)
        assert call(port, "GET", "/", {"Host": host})[0] == 403


def test_a_cross_origin_post_is_refused(local):
    port, _ = local
    same = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
    assert call(port, "POST", "/api/live/stop", same)[0] == 200
    assert call(port, "POST", "/api/live/stop")[0] == 200  # no Origin (curl, scripts)
    for origin in ("https://evil.example", "null", f"http://localhost:{port}", "http://127.0.0.1:1"):
        status = call(port, "POST", "/api/live/stop", {"Host": f"127.0.0.1:{port}", "Origin": origin})[0]
        assert status == 403, origin


def test_a_published_server_accepts_any_host():
    jobs = _Jobs()
    httpd = _Server(("0.0.0.0", 0), make_handler(WEB_DIR, jobs))  # noqa: S104 - what Docker uses
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        assert call(port, "GET", "/api/health", {"Host": "my-server.example"})[0] == 200
        assert call(port, "POST", "/api/live/stop", {"Host": "my-server.example"})[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        jobs.pool.shutdown(wait=False, cancel_futures=True)


def test_scripts_and_styles_have_a_fixed_type(local, monkeypatch):
    port, _ = local
    monkeypatch.setattr("mimetypes.guess_type", lambda *a, **k: ("text/plain", None))
    assert call(port, "GET", "/app.js")[2] == "text/javascript; charset=utf-8"
    assert call(port, "GET", "/style.css")[2] == "text/css; charset=utf-8"
    assert call(port, "GET", "/data/index.json")[2] == "application/json; charset=utf-8"
    assert call(port, "GET", "/fonts/inter-latin.woff2")[2] == "font/woff2"


def test_malformed_requests_get_an_answer_and_the_server_stays_up(local):
    port, _ = local
    assert b"400" in raw(port, b"GARBAGE\r\n\r\n")  # answered (Python 3.9 sends a bare error page)
    assert b" 414 " in raw(port, b"GET /" + b"a" * 70000 + b" HTTP/1.1\r\n\r\n").split(b"\r\n")[0] + b" "
    nul = raw(port, b"GET /%00 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    assert nul.startswith(b"HTTP/1.0 404")
    nul = raw(port, b"GET /a\x00b HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    assert nul.split(b" ")[1] in (b"400", b"404")
    assert raw(port, b"GET //[ HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").split(b" ")[1] in (b"400", b"404")
    assert call(port, "GET", "/api/health")[0] == 200


def test_the_handler_times_out_stalled_clients(local):
    assert make_handler(WEB_DIR, _Jobs()).timeout == 60


def test_a_second_upload_is_refused_before_it_is_read(local):
    port, jobs = local
    jobs.future = type("Running", (), {"done": lambda self: False})()
    try:
        body = b"x" * 200_000
        status, resp, _ = call(port, "POST", "/api/analyze", {"Content-Length": str(len(body))}, body)
        assert status == 409 and json.loads(resp)["started"] is False
        assert call(port, "POST", "/api/analyze", {"Content-Length": "0"})[0] == 413  # still validated first
    finally:
        jobs.future = None
    assert call(port, "GET", "/api/health")[0] == 200


def test_the_port_is_not_shared_on_windows(monkeypatch):
    assert _Server.allow_reuse_address is (os.name != "nt")


def test_sigterm_shuts_the_server_down_like_ctrl_c(monkeypatch):
    if not hasattr(signal, "SIGTERM") or os.name == "nt":
        pytest.skip("no way to send SIGTERM to ourselves here")
    stopped = []
    monkeypatch.setattr(server._Live, "stop", lambda self: stopped.append(True))
    threading.Timer(0.5, os.kill, args=(os.getpid(), signal.SIGTERM)).start()
    server.serve(port=0, open_browser=False)
    assert stopped
