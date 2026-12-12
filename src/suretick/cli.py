"""Command line.

suretick serve                    open the app (simulations, real market, live, your data)
suretick live --symbol btcusdt    open the app on the live page for one market
suretick analyze book.csv         analyse your own order book in the terminal
suretick sample-data book.csv     write an example order book CSV
suretick build-demo               regenerate the simulation data shipped with the app
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _add_server_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (this computer only)")
    p.add_argument("--port", type=int, default=None, help="default 8000, or the next free one")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")


def _print_scoreboard(payload: dict) -> None:
    rows = [
        ("Coverage (promise 90%)", "all.coverage", "{:.1%}"),
        ("Accuracy of the top guess", "all.accuracy", "{:.1%}"),
        ("Accuracy when it commits", "all.nonabstained_accuracy", "{:.1%}"),
        ("Says 'not sure'", "all.abstention", "{:.1%}"),
        ("Market-maker value (ticks/step)", "all.value", "{:+.3f}"),
        ("Retrains", "refits", "{:.0f}"),
        ("Switches to a stored model", "head_switches", "{:.0f}"),
    ]
    pols = payload["policies"]
    names = list(pols)
    print(payload["story"], "\n")
    print(f"{'':34s}" + "".join(f"{n:>16s}" for n in names))
    for label, key, fmt in rows:
        cells = []
        for n in names:
            v = pols[n]["summary"].get(key)
            cells.append(f"{(fmt.format(v) if v is not None else 'n/a'):>16s}")
        print(f"{label:34s}" + "".join(cells))
    print("\nregime_bank and shift_aware are ours; ks_retrain and static are baselines.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="suretick",
        description="Calibrated order book forecasting under regime shifts.",
    )
    ap.add_argument("--version", action="version", version=f"suretick {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    _add_server_options(sub.add_parser("serve", help="start the app on localhost (default command)"))
    lv = sub.add_parser("live", help="start the app on the live page (streams public Binance data)")
    lv.add_argument("--symbol", default="btcusdt")
    _add_server_options(lv)
    an = sub.add_parser("analyze", help="analyse an order book CSV (see `suretick sample-data`)")
    an.add_argument("csv", type=Path)
    an.add_argument("--step", type=float, default=None, help="seconds between rows (default: from the file)")
    an.add_argument("--out", type=Path, default=None, help="also save the full result as JSON")
    sd = sub.add_parser("sample-data", help="write an example order book CSV")
    sd.add_argument("out", type=Path, nargs="?", default=Path("suretick-sample-book.csv"))
    b = sub.add_parser("build-demo", help="regenerate the simulation data shipped with the app")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--jobs", type=int, default=5, help="parallel processes")
    args = ap.parse_args(argv)

    if args.cmd == "build-demo":
        from .demo import build_demo

        for path in build_demo(seed=args.seed, jobs=args.jobs):
            print("wrote", path)
        return 0
    if args.cmd == "sample-data":
        from .analyze import sample_csv

        args.out.write_text(sample_csv())
        print(f"wrote {args.out} (simulated: a harmless shift, then a harmful one)")
        return 0
    if args.cmd == "analyze":
        from .analyze import BookError, analyze_csv

        print("Analysing (about a minute for 30,000 rows)...", flush=True)
        try:
            payload = analyze_csv(args.csv, args.step)
        except (BookError, FileNotFoundError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        _print_scoreboard(payload)
        if args.out:
            args.out.write_text(json.dumps(payload))
            print(f"full result: {args.out}")
        return 0
    from .server import serve

    page = ""
    if args.cmd == "live":
        from .live import SYMBOLS

        if args.symbol.lower() not in SYMBOLS:
            print(f"error: --symbol must be one of {', '.join(SYMBOLS)}", file=sys.stderr)
            return 2
        page = f"#live/{args.symbol.lower()}"
    serve(
        host=getattr(args, "host", "127.0.0.1"),
        port=getattr(args, "port", None) or 8000,
        open_browser=not getattr(args, "no_browser", False),
        page=page,
        fallback=getattr(args, "port", None) is None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
