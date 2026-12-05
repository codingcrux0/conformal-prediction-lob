"""Figures for the report and slides, from results/benchmark (run run_benchmark.py first).

    python scripts/make_figures.py

Writes reports/figures/policies_recurring.png (the timeline figure comes from run_mvp.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from suretick.plots import bars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results/benchmark"))
    ap.add_argument("--out", type=Path, default=Path("reports/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    # keep_default_na: the scenario named "null" must not be read as a missing value
    summary = pd.read_csv(a.results / "summary.csv", keep_default_na=False, na_values=[""])
    bars(summary, a.out / "policies_recurring.png")
    print(f"figures -> {a.out}")


if __name__ == "__main__":
    main()
