"""Build the app's Real market page from recorded Binance books.

    python scripts/build_real_demo.py            # scheduled events, 2 newest clean shocks, 2 newest calm
    python scripts/build_real_demo.py --calm 3 --shocks 1

Windows follow configs/events.yaml (train 60 min, calibrate 20, then 20 min before and 60
min after the event). Writes src/suretick/web/data/real_<id>.json and real_index.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

from suretick.data.binance import load_book
from suretick.demo import DATA_DIR, payload_from_prepared
from suretick.realdata import prepare_window, recorded_range, utc, window_bounds
from suretick.stream import StreamConfig

STORIES = {
    "NFP": "The US jobs report (non-farm payrolls) came out at {t}. Macro news like this often "
    "changes how the order book behaves for a while.",
    "FOMC": "The US Federal Reserve announced its interest-rate decision at {t}.",
    "CPI": "US consumer price inflation (CPI) was published at {t}.",
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


SHOCK_STORY = (
    "A sudden burst of volatility at {t}: the price moved more than {r:g} times as fast over one minute "
    "as in the previous {h} hours (the frozen screen in configs/events.yaml)."
)


def clean_shocks(root, symbol, first, last, busy, rules, cfg, n):
    """The newest screened shocks whose windows have no feed gaps, as (center, title, story)."""
    from suretick.screen import find_shocks

    s = rules["shock_screen"]
    book = load_book(root, symbol, first, last, levels=1)
    found = find_shocks(book, s["vol_ratio"], s["lookback_h"], s["min_separation_h"], exclude=busy)
    out = []
    for t in sorted(found, reverse=True):
        if len(out) == n:
            break
        if isinstance(prepare_window(root, symbol, t, rules, cfg, f"shock {t:%m-%d %H:%M}"), str):
            continue  # too many gaps: skipped by the rule, not by us
        story = SHOCK_STORY.format(t=f"{t:%H:%M} UTC", r=s["vol_ratio"], h=s["lookback_h"])
        out.append((t, f"A sudden move, {t.day} {t:%b %H:%M} UTC", story))
    return out


def calm_candidates(root, symbol, first, last, busy, rules, n):
    """The newest calm window centres that pass the gap rule, at least 3 h away from any event."""
    book = load_book(root, symbol, first, last, levels=1)  # read once, slice per candidate
    gap = book["gap"].to_numpy()
    out = []
    for c in pd.date_range(first.ceil("30min"), last, freq="30min"):
        start, end = window_bounds(c, rules)
        if start < first or end > last or any(abs(c - b) < pd.Timedelta(hours=3) for b in busy):
            continue
        # Compare timestamps, not integers: pandas 3 stores times in microseconds, Timestamp.value is ns.
        lo, hi = (int(i) for i in book["time"].searchsorted([start, end]))
        share = float(gap[lo:hi].mean()) if hi > lo else 1.0
        if share <= rules["window"]["max_gap_share"]:
            out.append((share, c))
    chosen = []
    for _, c in sorted(out, key=lambda g: g[1], reverse=True):
        if all(abs(c - o) >= pd.Timedelta(hours=3) for o in chosen):
            chosen.append(c)
        if len(chosen) == n:
            break
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--rules", type=Path, default=Path("configs/events.yaml"))
    ap.add_argument("--calm", type=int, default=2)
    ap.add_argument("--shocks", type=int, default=2)
    a = ap.parse_args()
    rules = yaml.safe_load(a.rules.read_text())
    symbol = rules["symbol"]
    cfg = StreamConfig(h=rules["horizon_steps"])
    first, last = recorded_range(a.root, symbol)
    scheduled = [(utc(e["time"]), e["name"]) for e in rules["scheduled"]]
    windows = []
    for t, name in scheduled:
        start, end = window_bounds(t, rules)
        if first <= start and end <= last:
            key = next((k for k in STORIES if k in name), None)
            story = STORIES[key].format(t=f"{t:%H:%M} UTC") if key else f"{name} at {t:%H:%M} UTC."
            windows.append((t, name, story, name))
    taken = [t for t, _ in scheduled]
    recent = max(first, last - pd.Timedelta(days=4))  # newest windows only: skip the old recording
    for c, title, story in clean_shocks(a.root, symbol, recent, last, taken, rules, cfg, a.shocks):
        windows.append((c, title, story, f"shock {c:%m-%d %H:%M}"))
        taken.append(c)
    for c in calm_candidates(a.root, symbol, recent, last, taken, rules, a.calm):
        windows.append(
            (
                c,
                f"A calm stretch, {c.day} {c:%b %H:%M} UTC",
                "No scheduled news. A good system stays quiet here: few alarms and no needless retraining.",
                None,
            )
        )

    index = []
    for center, title, story, label in windows:
        start, end = window_bounds(center, rules)
        P = prepare_window(a.root, symbol, center, rules, cfg, label)
        if isinstance(P, str):
            print(f"{title}: skipped ({P})")
            continue
        when = f"{start.day} {start:%b %Y, %H:%M}–{end:%H:%M} UTC"
        full = (
            f"{symbol.upper()} on Binance, {when}. {story} "
            "Trained on the first hour, calibrated on the next 20 minutes, then replayed."
        )
        payload = payload_from_prepared(
            P, title, full, {"scenario": "real", "symbol": symbol, "center": str(center)}
        )
        rid = slug(f"{center:%Y%m%d-%H%M}-{title}")[:60]
        (DATA_DIR / f"real_{rid}.json").write_text(
            json.dumps(payload, separators=(",", ":"), allow_nan=False)
        )
        index.append({"id": rid, "title": title, "kind": "event" if label else "calm", "center": str(center)})
        print(f"{title}: ok -> real_{rid}.json")
    index.sort(key=lambda w: w["center"])
    (DATA_DIR / "real_index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(index)} window(s) in real_index.json")


if __name__ == "__main__":
    main()
