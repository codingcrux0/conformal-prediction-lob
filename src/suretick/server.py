"""Local web server for the demo app. Standard library only; binds to localhost by default.

Routes
    /                        the app (static files from ``suretick/web``)
    /api/status              {"live": true, "version", "update"}: the server features are available,
                             the running version, and a newer release on PyPI if there is one
    POST /api/run            simulate: ?scenario=both&seed=3 (one job at a time)
    POST /api/analyze        analyse an uploaded CSV order book (body = the file): ?step=0.1
    /api/sample.csv          an example CSV to try the upload with
    /api/job                 state of the current job: idle | running | done | error
    /api/result              the finished job's JSON
    POST /api/live/start     stream a Binance market: ?symbol=btcusdt (one at a time)
    /api/live/state          the live engine's state: ?since=<chart points already shown>
    /api/live/export.csv     the running session, one row per second, as a download
    /api/live/metrics        the live state in the Prometheus text format (for monitoring systems)
    /api/health              {"status": "ok", "version", "live"}: is the app up, and is a market streaming
    POST /api/live/stop      stop streaming
"""

from __future__ import annotations

import errno
import ipaddress
import json
import mimetypes
import os
import signal
import threading
import webbrowser
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import __version__
from .demo import SCENARIOS, WEB_DIR, build_payload
from .updates import UpdateNotice, update_command

MAX_UPLOAD = 150 * 2**20

MAX_SEED = 10_000

# Set here, not left to ``mimetypes`` (which reads the Windows registry, where .js may be text/plain: with
# nosniff the browser would then refuse to run the app).
CONTENT_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".html": "text/html",
    ".woff2": "font/woff2",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".csv": "text/csv",
}
LOCAL_NAMES = ("127.0.0.1", "localhost", "::1")


def _hostname(value: str) -> str:
    """The host part of a Host header value: no port, no brackets, lower case."""
    value = value.strip().lower()
    if value.startswith("["):
        return value[1 : value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _is_loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False


class _Server(ThreadingHTTPServer):
    # On Windows, address reuse lets a second server take a port that is already in use.
    allow_reuse_address = os.name != "nt"


def _analyze(data: bytes, step: float | None) -> dict:
    from .analyze import analyze_csv

    return analyze_csv(data, step)


class _Jobs:
    """Runs at most one job (simulation or analysis) at a time in a separate process, which
    keeps the page responsive."""

    def __init__(self) -> None:
        self.pool = ProcessPoolExecutor(max_workers=1)
        self.future: Future | None = None
        self.info: dict = {}
        self.lock = threading.Lock()

    def busy(self) -> bool:
        with self.lock:
            return self.future is not None and not self.future.done()

    def submit(self, info: dict, fn, *args) -> bool:
        with self.lock:
            if self.future is not None and not self.future.done():
                return False
            try:
                future = self.pool.submit(fn, *args)
            except BrokenProcessPool:  # a worker died (out of memory, crash): start a fresh pool
                self.pool.shutdown(wait=False, cancel_futures=True)
                self.pool = ProcessPoolExecutor(max_workers=1)
                future = self.pool.submit(fn, *args)
            self.info, self.future = info, future
            return True

    def start(self, scenario: str, seed: int) -> bool:
        return self.submit(
            {"kind": "simulation", "scenario": scenario, "seed": seed}, build_payload, scenario, seed
        )

    def state(self) -> dict:
        with self.lock:
            if self.future is None:
                return {"state": "idle"}
            if not self.future.done():
                return {**self.info, "state": "running"}
            err = self.future.exception()
            return (
                {**self.info, "state": "error", "error": str(err)} if err else {**self.info, "state": "done"}
            )

    def result(self) -> dict | None:
        with self.lock:
            if self.future is None or not self.future.done() or self.future.exception():
                return None
            return self.future.result()


class _Live:
    """At most one live market at a time."""

    def __init__(
        self, call_target: float | None = None, log_dir: str | None = None, webhook: str | None = None
    ) -> None:
        self.runner = None
        self.lock = threading.Lock()
        self.options = {"log_dir": log_dir, "webhook": webhook}
        if call_target is not None:
            self.options["call_target"] = call_target

    def start(self, symbol: str) -> dict:
        from .live import LiveRunner

        with self.lock:
            if self.runner is not None and self.runner.symbol == symbol and not self.runner._stop.is_set():
                return self.runner.state()
            if self.runner is not None:
                self.runner.stop()
            self.runner = LiveRunner(symbol, **self.options).start()
            return self.runner.state()

    def stop(self) -> None:
        with self.lock:
            if self.runner is not None:
                self.runner.stop()
                self.runner = None

    def state(self, since: int) -> dict:
        with self.lock:
            runner = self.runner
        return runner.state(since) if runner else {"status": "stopped"}

    def metrics(self) -> str:
        from .ops import metrics_text

        with self.lock:
            runner = self.runner
        if runner is None:
            return metrics_text({"status": "stopped"})
        return metrics_text(runner.state(), runner.ops())

    def running(self) -> bool:
        with self.lock:
            return self.runner is not None and not self.runner._stop.is_set()

    def export(self) -> tuple[str, str] | None:
        with self.lock:
            runner = self.runner
        return (runner.symbol, runner.export_csv()) if runner else None


def make_handler(web_dir: Path, jobs: _Jobs, live: _Live | None = None, notice: UpdateNotice | None = None):
    root = web_dir.resolve()
    live = live or _Live()

    class Handler(BaseHTTPRequestHandler):
        server_version = "suretick"
        timeout = 60  # seconds a client may stall, so a dead upload cannot hold a thread forever

        def log_message(self, fmt, *args):  # quiet: one line per API call is plenty
            if getattr(self, "path", "").startswith("/api/"):  # unset for a malformed request line
                super().log_message(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _blocked(self, unsafe: bool) -> bool:
            """On a loopback-only server, refuse requests that a web page in the user's browser could make:
            a Host that is not this computer (DNS rebinding) and, for a POST, a foreign Origin (CSRF)."""
            if not _is_loopback(self.server.server_address[0]):
                return False  # published on purpose (e.g. a container): any name may reach it
            host = self.headers.get("Host")
            origin = self.headers.get("Origin")
            bad = host is not None and _hostname(host) not in LOCAL_NAMES
            if unsafe and origin is not None:
                bad = bad or host is None or urlparse(origin).netloc.lower() != host.strip().lower()
            if bad:
                self.close_connection = True
                self._json({"error": "request refused: wrong Host or Origin"}, 403)
            return bad

        def _parse(self):
            try:
                return urlparse(self.path)
            except ValueError:
                self._json({"error": "bad request"}, 400)
                return None

        def do_GET(self):
            if self._blocked(False):
                return
            url = self._parse()
            if url is None:
                return
            if url.path == "/api/status":
                from .live import SYMBOLS, load_live_model

                shipped = [s for s in SYMBOLS if load_live_model(s) is not None]
                return self._json(
                    {
                        "live": True,
                        "version": __version__,
                        "update": notice.available if notice else None,
                        # right on any system: the Python that runs this app, asked to upgrade the package
                        "update_command": update_command(),
                        "scenarios": list(SCENARIOS),
                        "symbols": list(SYMBOLS),
                        "shipped_models": shipped,
                    }
                )
            if url.path == "/api/live/state":
                try:
                    since = max(int(parse_qs(url.query).get("since", ["0"])[0]), 0)
                except ValueError:
                    return self._json({"error": "since must be an integer"}, 400)
                return self._json(live.state(since))
            if url.path == "/api/health":
                return self._json({"status": "ok", "version": __version__, "live": live.running()})
            if url.path == "/api/live/metrics":
                return self._send(200, live.metrics().encode(), "text/plain; version=0.0.4; charset=utf-8")
            if url.path == "/api/live/export.csv":
                out = live.export()
                if out is None:
                    return self._json({"error": "no live session to export"}, 404)
                symbol, text = out
                return self._send(
                    200,
                    text.encode(),
                    "text/csv; charset=utf-8",
                    {"Content-Disposition": f'attachment; filename="suretick-live-{symbol}.csv"'},
                )
            if url.path == "/api/sample.csv":
                from .analyze import sample_csv

                return self._send(
                    200,
                    sample_csv().encode(),
                    "text/csv; charset=utf-8",
                    {"Content-Disposition": 'attachment; filename="suretick-sample-book.csv"'},
                )
            if url.path == "/api/job":
                return self._json(jobs.state())
            if url.path == "/api/result":
                result = jobs.result()
                return self._json(result) if result else self._json({"error": "no finished run"}, 404)
            rel = "index.html" if url.path in ("", "/") else url.path.lstrip("/")
            try:
                target = (root / rel).resolve()
                found = root in target.parents and target.is_file()  # no path traversal
            except (ValueError, OSError):  # e.g. a NUL byte in the path
                found = False
            if not found:
                return self._send(404, b"Not found", "text/plain; charset=utf-8")
            ctype = (
                CONTENT_TYPES.get(target.suffix.lower())
                or mimetypes.guess_type(target.name)[0]
                or "application/octet-stream"
            )
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)

        def do_POST(self):
            if self._blocked(True):
                return
            url = self._parse()
            if url is None:
                return
            q = parse_qs(url.query)
            if url.path == "/api/run":
                return self._run(q)
            if url.path == "/api/analyze":
                return self._analyze(q)
            if url.path == "/api/live/start":
                from .live import SYMBOLS

                symbol = q.get("symbol", [""])[0].lower()
                if symbol not in SYMBOLS:
                    return self._json({"error": f"symbol must be one of {list(SYMBOLS)}"}, 400)
                return self._json(live.start(symbol))
            if url.path == "/api/live/stop":
                live.stop()
                return self._json({"status": "stopped"})
            return self._json({"error": "not found"}, 404)

        def _run(self, q):
            scenario = q.get("scenario", [""])[0]
            try:
                seed = int(q.get("seed", ["0"])[0])
            except ValueError:
                return self._json({"error": "seed must be an integer"}, 400)
            if scenario not in SCENARIOS or not 0 <= seed <= MAX_SEED:
                return self._json(
                    {"error": f"scenario must be one of {list(SCENARIOS)}; seed 0-{MAX_SEED}"}, 400
                )
            started = jobs.start(scenario, seed)
            return self._json({"started": started, **jobs.state()}, 202 if started else 409)

        def _drain(self, length: int) -> None:
            """Read and drop an upload we are not going to use, a piece at a time."""
            try:
                while length > 0:
                    chunk = self.rfile.read(min(length, 1 << 20))
                    if not chunk:
                        break
                    length -= len(chunk)
            except OSError:
                pass
            self.close_connection = True

        def _analyze(self, q):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                step = float(q["step"][0]) if q.get("step", [""])[0] else None
            except ValueError:
                return self._json({"error": "bad Content-Length or step"}, 400)
            if step is not None and not 0 < step <= 3600:
                return self._json({"error": "step must be between 0 and 3600 seconds"}, 400)
            if not 0 < length <= MAX_UPLOAD:
                limit = MAX_UPLOAD // 2**20
                return self._json({"error": f"upload a CSV file (not empty, at most {limit} MB)"}, 413)
            if jobs.busy():  # say so before taking the file into memory
                self._drain(length)
                return self._json({"started": False, **jobs.state()}, 409)
            try:
                data = self.rfile.read(length)
            except OSError:  # the upload stalled (timeout) or the client went away
                self.close_connection = True
                return
            if len(data) < length:
                return self._json({"error": "the upload ended early"}, 400)
            from .analyze import BookError, read_book_csv

            try:  # check the file now, so mistakes are reported at once, not after a minute
                read_book_csv(data)
            except BookError as e:
                return self._json({"error": str(e)}, 400)
            started = jobs.submit({"kind": "analysis"}, _analyze, data, step)
            return self._json({"started": started, **jobs.state()}, 202 if started else 409)

    return Handler


def bind(host: str, port: int, handler, fallback: bool = False) -> ThreadingHTTPServer:
    """Open the server on ``port``. When it is busy (usually another SureTick still running), take the
    next free port if ``fallback`` is set (the default port), otherwise stop with a plain message."""
    for candidate in range(port, port + (20 if fallback else 1)):
        try:
            httpd = _Server((host, candidate), handler)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            continue
        if candidate != port:
            print(f"Port {port} is in use (is SureTick already running?), so this copy uses {candidate}.")
        return httpd
    raise SystemExit(
        f"Port {port} is already in use, most likely by another SureTick that is still running. "
        f"Open http://{host}:{port}/ to use it, or start this one on another port: "
        f"suretick serve --port {port + 10}"
    )


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
    page: str = "",
    fallback: bool = False,
    call_target: float | None = None,
    log_dir: str | None = None,
    webhook: str | None = None,
) -> None:
    jobs, live, notice = _Jobs(), _Live(call_target, log_dir, webhook), UpdateNotice()
    httpd = bind(host, port, make_handler(WEB_DIR, jobs, live, notice), fallback)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"suretick is running at {url}  (press Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.4, webbrowser.open, args=(url + page,)).start()
    previous = None
    try:  # `docker stop` and `kill` send SIGTERM: shut down as for Ctrl+C (stop streaming, flush the log)
        previous = signal.signal(signal.SIGTERM, _raise_interrupt)
    except (ValueError, OSError):  # not the main thread, or no such signal here
        pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if previous is not None:
            try:
                signal.signal(signal.SIGTERM, previous)
            except (ValueError, OSError):
                pass
        httpd.server_close()
        live.stop()
        jobs.pool.shutdown(wait=False, cancel_futures=True)
