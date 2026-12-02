"""Local web server for the demo app. Standard library only; binds to localhost by default.

Routes
    /                      the app (static files from ``lobcp/web``)
    /api/status            {"live": true}: tells the page it can run new seeds
    POST /api/run          start a run: ?scenario=both&seed=3 (one at a time)
    /api/job               state of the current run: idle | running | done | error
    /api/result            the finished run's JSON
"""

from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from concurrent.futures import Future, ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .demo import SCENARIOS, WEB_DIR, build_payload

MAX_SEED = 10_000


class _Jobs:
    """Runs at most one simulation at a time in a separate process (keeps the page responsive)."""

    def __init__(self) -> None:
        self.pool = ProcessPoolExecutor(max_workers=1)
        self.future: Future | None = None
        self.key: tuple[str, int] | None = None
        self.lock = threading.Lock()

    def start(self, scenario: str, seed: int) -> bool:
        with self.lock:
            if self.future is not None and not self.future.done():
                return False
            self.key = (scenario, seed)
            self.future = self.pool.submit(build_payload, scenario, seed)
            return True

    def state(self) -> dict:
        with self.lock:
            if self.future is None:
                return {"state": "idle"}
            scenario, seed = self.key
            base = {"scenario": scenario, "seed": seed}
            if not self.future.done():
                return {**base, "state": "running"}
            err = self.future.exception()
            return {**base, "state": "error", "error": str(err)} if err else {**base, "state": "done"}

    def result(self) -> dict | None:
        with self.lock:
            if self.future is None or not self.future.done() or self.future.exception():
                return None
            return self.future.result()


def make_handler(web_dir: Path, jobs: _Jobs):
    root = web_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        server_version = "lobcp"

        def log_message(self, fmt, *args):  # quiet: one line per API call is plenty
            if self.path.startswith("/api/"):
                super().log_message(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/status":
                return self._json({"live": True, "scenarios": list(SCENARIOS)})
            if url.path == "/api/job":
                return self._json(jobs.state())
            if url.path == "/api/result":
                result = jobs.result()
                return self._json(result) if result else self._json({"error": "no finished run"}, 404)
            rel = "index.html" if url.path in ("", "/") else url.path.lstrip("/")
            target = (root / rel).resolve()
            if root not in target.parents or not target.is_file():  # no path traversal
                return self._send(404, b"Not found", "text/plain; charset=utf-8")
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != "/api/run":
                return self._json({"error": "not found"}, 404)
            q = parse_qs(url.query)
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

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    jobs = _Jobs()
    httpd = ThreadingHTTPServer((host, port), make_handler(WEB_DIR, jobs))
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"lobcp is running at {url}  (press Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
        jobs.pool.shutdown(wait=False, cancel_futures=True)
