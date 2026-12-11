"""Record Binance spot order book snapshots (top 20 levels every 100 ms) to disk.

    python scripts/collect_binance.py --symbols btcusdt ethusdt --out data/raw

Keep it running (on macOS: ``caffeinate -dims python scripts/collect_binance.py ...`` stops
the laptop from sleeping). Run it on two machines at once: the loader merges both
recordings by Binance's update id, so one machine's gap is filled by the other.

Files: <out>/<collector>/<symbol>/<YYYYMMDD_HH>.<run id>.jsonl.gz (UTC hour; every run
writes new files, so a crashed run can never corrupt a later one), one JSON object per
line: {"r": receive time in ms (UTC), "u": lastUpdateId, "b": [[price, size], ...], "a": ...}.
Public market data only; no account or API key is used.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import socket
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path

import certifi
import websockets

URL = "wss://data-stream.binance.vision/stream?streams="


class HourlyWriter:
    """Appends lines to one gzip file per symbol per UTC hour."""

    def __init__(self, root: Path):
        self.root, self.files, self.last_flush = root, {}, time.time()
        self.run_id = datetime.now(timezone.utc).strftime("%H%M%S")

    def write(self, symbol: str, ms: int, line: str) -> None:
        hour = datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y%m%d_%H")
        key = (symbol, hour)
        if key not in self.files:
            for old in [k for k in self.files if k[0] == symbol]:
                self.files.pop(old).close()
            path = self.root / symbol / f"{hour}.{self.run_id}.jsonl.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.files[key] = gzip.open(path, "at", compresslevel=6)
        self.files[key].write(line + "\n")
        if time.time() - self.last_flush > 5:  # make data readable on disk every 5 s
            for f in self.files.values():
                f.flush()
            self.last_flush = time.time()

    def close(self) -> None:
        for f in self.files.values():
            f.close()


def to_line(raw: str | bytes, ms: int) -> tuple[str, str] | None:
    """(symbol, line to store) for one stream message, or None if it carries no book.

    On 8 Dec 2026 one message without ``lastUpdateId`` stopped the recorder for good, and
    the Fed and CPI releases were lost. Unusable messages are now skipped and counted.
    """
    try:
        msg = json.loads(raw)
        sym, d = msg["stream"].split("@")[0], msg["data"]
        line = {"r": ms, "u": d["lastUpdateId"], "b": d["bids"], "a": d["asks"]}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return sym, json.dumps(line, separators=(",", ":"))


async def collect(symbols: list[str], root: Path, stop_at: float | None) -> None:
    url = URL + "/".join(f"{s}@depth20@100ms" for s in symbols)
    ctx = ssl.create_default_context(cafile=certifi.where())
    writer, backoff, count, last_log = HourlyWriter(root), 1.0, 0, time.time()
    skipped = 0
    try:
        while stop_at is None or time.time() < stop_at:
            try:
                async with websockets.connect(url, ssl=ctx, ping_interval=20, max_size=2**22) as ws:
                    print(f"connected: {', '.join(symbols)}", flush=True)
                    backoff = 1.0
                    async for raw in ws:
                        ms = time.time_ns() // 1_000_000
                        parsed = to_line(raw, ms)
                        if parsed is None:
                            skipped += 1
                            if skipped <= 20:  # keep a sample for diagnosis, not a flood
                                print(f"skipped a message without book data: {str(raw)[:200]}", flush=True)
                            continue
                        writer.write(parsed[0], ms, parsed[1])
                        count += 1
                        if time.time() - last_log > 60:
                            print(
                                f"{datetime.now(timezone.utc):%H:%M:%S} UTC  {count} snapshots"
                                + (f", {skipped} skipped" if skipped else ""),
                                flush=True,
                            )
                            last_log = time.time()
                        if stop_at and time.time() >= stop_at:
                            break
            except (OSError, websockets.WebSocketException) as e:
                # Binance closes every connection after 24 h; networks drop. Reconnect.
                print(f"disconnected ({type(e).__name__}: {e}); retry in {backoff:.0f}s", flush=True)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
            except Exception as e:  # noqa: BLE001 - a recorder must outlive any one bad moment
                print(f"unexpected error ({type(e).__name__}: {e}); retry in {backoff:.0f}s", flush=True)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
    finally:
        writer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", nargs="+", default=["btcusdt", "ethusdt"])
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument(
        "--collector",
        default=socket.gethostname().split(".")[0],
        help="name of this machine (default: hostname)",
    )
    ap.add_argument("--hours", type=float, default=None, help="stop after this many hours")
    a = ap.parse_args()
    stop_at = time.time() + a.hours * 3600 if a.hours else None
    try:
        asyncio.run(collect([s.lower() for s in a.symbols], a.out / a.collector, stop_at))
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
