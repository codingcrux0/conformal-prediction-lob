"""Figures for the report and slides, from results/benchmark (run run_benchmark.py first).

    python scripts/make_figures.py

Writes reports/figures/policies_both.png (the timeline figure comes from run_mvp.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lobcp.plots import bars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results/benchmark"))
    ap.add_argument("--out", type=Path, default=Path("reports/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bars(pd.read_csv(a.results / "summary.csv"), a.out / "policies_both.png")
    print(f"figures -> {a.out}")


if __name__ == "__main__":
    main()
