"""Command line.

suretick serve                    open the app (simulations, real market, live, your data)
suretick live --symbol btcusdt    open the app on the live page for one market
suretick analyze book.csv         analyse your own order book in the terminal
suretick sample-data book.csv     write an example order book CSV
suretick trust forecasts.csv      trust decisions for your own model's forecasts (any model)
suretick sample-forecasts f.csv   write an example forecasts CSV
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
    p.add_argument(
        "--call-target",
        type=float,
        default=None,
        metavar="0.75",
        help="accuracy the live up/down calls aim for, 0.5 to 0.95 (higher: fewer calls; default 0.75)",
    )
    p.add_argument("--log-dir", default=None, help="write an audit log (JSON lines) of live sessions here")
    p.add_argument("--webhook", default=None, help="POST each live event (alarm, retrain, switch) to a URL")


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


def _print_trust(report: dict) -> None:
    w = report["ways"]
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
    print(
        f"{report['rows']:,} forecasts: {report['calibration_rows']:,} taught the layer what healthy looks "
        f"like, {report['decided_rows']:,} were decided on."
    )
    print(
        f"Time spent: trusted {report['healthy_share']:.1%}, standing down {report['stand_down_share']:.1%}, "
        f"remapped {report['remapped_share']:.1%}."
    )
    names = {
        "stand_down": "stood down",
        "adapted": "remapped to the new market",
        "recovered": "trusted again",
    }
    for e in report["events"]:
        print(f"  row {e['row']:>9,}: {names.get(e['type'], e['type'])}")
    labels = {
        "every_forecast": "act on every forecast",
        "commit_rule": "commit rule alone",
        "trust_layer": "trust layer",
    }
    head = f"\n{'':26s}{'acts':>8s}{'right when it acts':>20s}"
    head += f"{'value (ticks/step)':>20s}" if report["has_value"] else ""
    print(head)
    for k, label in labels.items():
        row = f"{label:26s}{pct(w[k]['acts']):>8s}{pct(w[k]['hit_rate']):>20s}"
        if report["has_value"]:
            row += f"{w[k]['value']:>+20.3f}"
        print(row)
    if report["has_value"]:
        print(
            "\nValue is a forecast-quality yardstick (pull the quote the forecast says is stale), "
            "not a profit claim."
        )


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
    tr = sub.add_parser("trust", help="trust decisions for your own model's forecasts (see sample-forecasts)")
    tr.add_argument("csv", type=Path)
    tr.add_argument("--horizon", type=int, default=10, help="steps until an outcome is known (default 10)")
    tr.add_argument(
        "--calibration", type=float, default=0.25, help="share of rows that teach the layer (default 0.25)"
    )
    tr.add_argument(
        "--no-adapt", action="store_true", help="only stand down; never remap the model's outputs"
    )
    tr.add_argument("--out", type=Path, default=None, help="also save one decision per row as CSV")
    sf = sub.add_parser("sample-forecasts", help="write an example forecasts CSV")
    sf.add_argument("out", type=Path, nargs="?", default=Path("suretick-sample-forecasts.csv"))
    sd = sub.add_parser("sample-data", help="write an example order book CSV")
    sd.add_argument("out", type=Path, nargs="?", default=Path("suretick-sample-book.csv"))
    b = sub.add_parser("build-demo", help="regenerate the simulation data shipped with the app")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--jobs", type=int, default=5, help="parallel processes")
    b.add_argument("--seeds", type=int, default=None, help="build seeds 0 to N-1 for every scenario")
    b.add_argument("--keep-existing", action="store_true", help="do not rebuild files that already exist")
    args = ap.parse_args(argv)
    port = getattr(args, "port", None)
    if port is not None and not 1 <= port <= 65535:
        ap.error("--port must be between 1 and 65535")
    if args.cmd == "build-demo" and args.jobs < 1:
        ap.error("--jobs must be at least 1")

    if args.cmd == "build-demo":
        from .demo import build_demo

        for path in build_demo(
            seed=args.seed,
            jobs=args.jobs,
            seeds=None if args.seeds is None else tuple(range(args.seeds)),
            keep_existing=args.keep_existing,
        ):
            print("wrote", path)
        return 0
    if args.cmd == "sample-data":
        from .analyze import sample_csv

        args.out.write_text(sample_csv())
        print(f"wrote {args.out} (simulated: a harmless shift, then a harmful one)")
        return 0
    if args.cmd == "sample-forecasts":
        from .forecasts import sample_csv as sample_forecasts

        print("Simulating a market and training a model (a few seconds)...", flush=True)
        args.out.write_text(sample_forecasts())
        print(f"wrote {args.out} (simulated: a model trained once, then the market turns against it)")
        return 0
    if args.cmd == "trust":
        from .forecasts import ForecastError, analyze_forecasts, decisions_csv, read_forecasts

        print("Reading and running the trust layer (about 20 seconds)...", flush=True)
        try:
            probs, y, econ = read_forecasts(args.csv)
            report = analyze_forecasts(
                probs, y, econ, args.horizon, args.calibration, adapt=not args.no_adapt
            )
        except (ForecastError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        _print_trust(report)
        if args.out:
            args.out.write_text(decisions_csv(report))
            print(f"decisions: {args.out}")
        return 0
    if args.cmd == "analyze":
        from .analyze import BookError, analyze_csv

        print("Analysing (about a minute for 30,000 rows)...", flush=True)
        try:
            payload = analyze_csv(args.csv, args.step)
        except (BookError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        _print_scoreboard(payload)
        if args.out:
            args.out.write_text(json.dumps(payload))
            print(f"full result: {args.out}")
        return 0
    from .server import serve

    target = getattr(args, "call_target", None)
    if target is not None and not 0.5 <= target <= 0.95:
        print("error: --call-target must be between 0.5 and 0.95", file=sys.stderr)
        return 2
    hook = getattr(args, "webhook", None)
    if hook:
        from .ops import check_webhook_url

        try:
            check_webhook_url(hook)
        except ValueError as e:
            print(f"error: --webhook: {e}", file=sys.stderr)
            return 2
    page = ""
    if args.cmd == "live":
        from .live import SYMBOLS

        if args.symbol.lower() not in SYMBOLS:
            print(f"error: --symbol must be one of {', '.join(SYMBOLS)}", file=sys.stderr)
            return 2
        page = f"#live/{args.symbol.lower()}"
    host = getattr(args, "host", "127.0.0.1")
    try:
        serve(
            host=host,
            port=8000 if port is None else port,
            open_browser=not getattr(args, "no_browser", False),
            page=page,
            fallback=port is None,
            call_target=target,
            log_dir=getattr(args, "log_dir", None),
            webhook=hook,
        )
    except OSError as e:  # e.g. an unknown host name, an address this computer does not have, no permission
        print(f"error: cannot start the server on {host}: {e.strerror or e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
