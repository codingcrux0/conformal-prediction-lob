"""Command line: ``lobcp serve`` opens the app; ``lobcp build-demo`` rebuilds its data."""

from __future__ import annotations

import argparse
import sys

from . import __version__


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="lobcp",
        description="Calibrated order book forecasting under regime shifts: interactive demo.",
    )
    ap.add_argument("--version", action="version", version=f"lobcp {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="start the app on localhost (default command)")
    s.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (this computer only)")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    b = sub.add_parser("build-demo", help="regenerate the demo data shipped with the app")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--jobs", type=int, default=5, help="parallel processes")
    args = ap.parse_args(argv)

    if args.cmd == "build-demo":
        from .demo import build_demo

        for path in build_demo(seed=args.seed, jobs=args.jobs):
            print("wrote", path)
        return 0
    from .server import serve

    serve(
        host=getattr(args, "host", "127.0.0.1"),
        port=getattr(args, "port", 8000),
        open_browser=not getattr(args, "no_browser", False),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
