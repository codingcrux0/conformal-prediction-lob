"""Load recordings from ``scripts/collect_binance.py`` into the common book format.

Output rows are on a regular 100 ms grid (the last snapshot seen at each grid time), so
"h steps" always means the same wall-clock horizon. Grid points after a feed gap longer
than ``max_gap_s`` are marked ``gap = True``; evaluation drops windows that touch them.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

STEP_MS = 100


def _read_files(paths: list[Path], levels: int) -> pd.DataFrame:
    rows = []
    for p in paths:
        lines = []
        with gzip.open(p, "rt") as f:
            try:
                for line in f:
                    lines.append(line)
            except (EOFError, gzip.BadGzipFile):  # still being written, or cut by a crash
                pass
            for line in lines:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:  # last line cut by a crash or a live writer
                    continue
                if len(d["b"]) < levels or len(d["a"]) < levels:
                    continue
                rows.append(
                    [d["r"], d["u"]]
                    + [float(x) for lv in d["b"][:levels] for x in lv]
                    + [float(x) for lv in d["a"][:levels] for x in lv]
                )
    cols = ["r", "u"]
    cols += [f"bid_{k}_{i}" for i in range(1, levels + 1) for k in ("px", "sz")]
    cols += [f"ask_{k}_{i}" for i in range(1, levels + 1) for k in ("px", "sz")]
    return pd.DataFrame(rows, columns=cols)


def load_book(
    root: Path,
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    levels: int = 5,
    max_gap_s: float = 2.0,
) -> pd.DataFrame:
    """Merge every collector under ``root`` for one symbol and time range (UTC)."""
    start, end = (pd.Timestamp(t) for t in (start, end))
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    hours = pd.date_range(start.floor("h"), end, freq="h")
    names = {f"{h:%Y%m%d_%H}" for h in hours}
    paths = sorted(p for p in Path(root).glob(f"*/{symbol}/*.jsonl.gz") if p.name[:11] in names)
    if not paths:
        raise FileNotFoundError(f"no recordings for {symbol} in {root} between {start} and {end}")
    raw = _read_files(paths, levels)
    if raw.empty:
        raise FileNotFoundError(f"recordings for {symbol} contain no complete snapshots yet")
    # Two collectors see the same updates: keep the earliest arrival of each update id.
    raw = raw.sort_values("r", kind="stable").drop_duplicates("u", keep="first")
    t0, t1 = int(start.value // 1_000_000), int(end.value // 1_000_000)
    grid = np.arange(t0, t1, STEP_MS)
    pos = np.searchsorted(raw["r"].to_numpy(), grid, side="right") - 1
    ok = pos >= 0
    book = raw.iloc[np.clip(pos, 0, None)].reset_index(drop=True)
    age = grid - book["r"].to_numpy()
    out = book.drop(columns=["r", "u"])
    out.insert(0, "ts", (grid - t0) / 1000.0)
    out["time"] = pd.to_datetime(grid, unit="ms", utc=True)
    out["gap"] = ~ok | (age > max_gap_s * 1000)
    return out
