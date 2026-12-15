"""Operations: an audit log, alert webhooks and a metrics page for the live engine.

All three are optional and off by default. They listen to the engine through its ``sinks`` (one call per
chart point and per event), and none of them can stop the stream: a failure is counted, not raised.

* ``AuditLog``  one JSON object per line: every chart point and every event, in a new file per session.
* ``Webhook``   a POST of each event (alarm, retrain, switch) to a URL, sent from a background thread.
* ``metrics_text``  the live state in the Prometheus text format, for any monitoring system to scrape.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from . import __version__


class AuditLog:
    """Append every point and event of one live session to ``<dir>/suretick-<symbol>-<utc time>.jsonl``."""

    def __init__(self, directory: str | Path, symbol: str):
        self.dir = Path(directory).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.path = self.dir / f"suretick-{symbol}-{stamp}.jsonl"
        self._file = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self.lines = 0

    def __call__(self, kind: str, record: dict) -> None:
        line = json.dumps({"kind": kind, **record}, separators=(",", ":"), default=str)
        with self._lock:
            if self._file.closed:
                return
            self._file.write(line + "\n")
            self._file.flush()  # one line a second: cheap, and a crash loses nothing
            self.lines += 1

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()


def check_webhook_url(url: str) -> str:
    """The URL if it is a plain http(s) address, else a ValueError saying why."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("the webhook must be an http:// or https:// address")
    return url


class Webhook:
    """POST each event as JSON to ``url`` from one background thread (never on the forecasting path)."""

    def __init__(self, url: str, symbol: str, timeout: float = 3.0, kinds: tuple[str, ...] = ()):
        self.url, self.symbol, self.timeout, self.kinds = check_webhook_url(url), symbol, timeout, kinds
        self.sent = self.failed = self.dropped = 0
        self._q: queue.Queue = queue.Queue(maxsize=100)
        self._thread = threading.Thread(target=self._run, name="suretick-webhook", daemon=True)
        self._thread.start()

    def __call__(self, kind: str, record: dict) -> None:
        if kind != "event" or (self.kinds and record.get("type") not in self.kinds):
            return
        try:
            self._q.put_nowait(record)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            record = self._q.get()
            if record is None:
                return
            body = json.dumps(
                {"source": "suretick", "version": __version__, "symbol": self.symbol, "event": record}
            )
            req = urllib.request.Request(
                self.url, body.encode(), {"Content-Type": "application/json", "User-Agent": "suretick"}
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 - http(s) only, checked
                    r.read(0)
                self.sent += 1
            except Exception:  # noqa: BLE001 - an unreachable receiver must never matter to the forecasts
                self.failed += 1

    def close(self) -> None:
        """Tell the worker to stop. Never blocks: if the queue is full (a slow receiver), the oldest
        waiting event is dropped to make room for the stop signal."""
        while True:
            try:
                self._q.put_nowait(None)
                return
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass


def _label(value: str) -> str:
    return re.sub(r'[\\"\n]', "_", str(value))


def metrics_text(state: dict, ops: dict | None = None) -> str:
    """The live state in the Prometheus text exposition format (one scrape = one call)."""
    out: list[str] = []

    def gauge(name: str, help_: str, value, labels: str = "", kind: str = "gauge") -> None:
        if value is None:
            return
        if not any(line.startswith(f"# TYPE {name} ") for line in out):
            out.extend([f"# HELP {name} {help_}", f"# TYPE {name} {kind}"])
        out.append(f"{name}{labels} {value}")

    running = state.get("status") not in (None, "stopped")
    streaming = state.get("status") in ("live", "learning")  # not while stale, reconnecting or in error
    gauge("suretick_up", "1 while a live market is streaming.", int(streaming))
    gauge(
        "suretick_info",
        "Version and market.",
        1,
        f'{{version="{__version__}",symbol="{_label(state.get("symbol", ""))}"}}',
    )
    if running:
        calls = state.get("calls") or {}
        gauge(
            "suretick_forecasts_checked_total",
            "Forecasts whose outcome has been checked.",
            state.get("matured"),
            kind="counter",
        )
        gauge(
            "suretick_coverage_ratio",
            "Share of outcomes inside the answer set (promise 0.9).",
            state.get("coverage"),
        )
        gauge("suretick_accuracy_ratio", "Share of top guesses that were right.", state.get("accuracy"))
        gauge(
            "suretick_commit_accuracy_ratio",
            "Accuracy of the forecasts it committed to.",
            state.get("commit_accuracy"),
        )
        gauge("suretick_abstention_ratio", "Share of forecasts answered 'not sure'.", state.get("abstention"))
        gauge("suretick_calls_total", "Directional calls made.", calls.get("made"), kind="counter")
        gauge("suretick_calls_per_hour", "Directional calls per hour of forecasting.", calls.get("per_hour"))
        gauge(
            "suretick_call_accuracy_ratio",
            "Share of calls that were right (flat counts as a miss).",
            calls.get("accuracy"),
        )
        for name, v in zip(("down", "flat", "up"), state.get("coverage_by_class") or []):
            gauge(
                "suretick_coverage_by_class_ratio", "Coverage given the true class.", v, f'{{class="{name}"}}'
            )
        for kind_, n in (state.get("counts") or {}).items():
            gauge(
                "suretick_events_total",
                "Events by type (alarms, retrains, switches).",
                n,
                f'{{type="{_label(kind_)}"}}',
                "counter",
            )
        lat = state.get("latency_ms") or {}
        for q, key in (("0.5", "forecast_us_p50"), ("0.99", "forecast_us_p99")):
            gauge(
                "suretick_forecast_microseconds", "Snapshot to forecast.", lat.get(key), f'{{quantile="{q}"}}'
            )
        gauge("suretick_step_milliseconds_mean", "Whole step including drift checks.", lat.get("mean"))
        gauge(
            "suretick_skipped_messages_total",
            "Feed messages skipped as unusable.",
            state.get("skipped_messages"),
            kind="counter",
        )
    for name, v in (ops or {}).items():
        gauge(f"suretick_{name}", f"Operations counter {name}.", v, kind="counter")
    return "\n".join(out) + "\n"
