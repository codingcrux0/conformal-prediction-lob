"""Aggregate per-run metrics into tables: mean and 95% bootstrap CI over runs/events."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import bootstrap_ci

KEY_METRICS = [
    "all.accuracy",
    "all.coverage",
    "all.coverage_gap",
    "all.set_size",
    "all.abstention",
    "all.nonabstained_accuracy",
    "all.value",
    "all.value_argmax",
    "head_switches",
    "refits",
    "model_swaps",
    "unnecessary_refits",
]


def summarize_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95% bootstrap CI over seeds for each scenario x policy x metric."""
    metric_cols = [c for c in df.columns if c not in ("scenario", "seed", "policy")]
    out = []
    for (sc, pol), g in df.groupby(["scenario", "policy"], sort=False):
        for col in metric_cols:
            vals = pd.to_numeric(g[col], errors="coerce").to_numpy()
            if np.isfinite(vals).any():
                mean, lo, hi = bootstrap_ci(vals)
                found = int(np.isfinite(vals).sum())
                out.append(
                    {
                        "scenario": sc,
                        "policy": pol,
                        "metric": col,
                        "mean": mean,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "n": found,
                    }
                )
    return pd.DataFrame(out)


def markdown_tables(summary: pd.DataFrame, scenarios: list[str]) -> str:
    lines = []
    for sc in scenarios:
        s = summary[summary.scenario == sc]
        metrics = [
            m
            for m in s.metric.unique()
            if m in KEY_METRICS
            or m.startswith(("detected", "delay_s", "false_alarms", "concept_after", "covariate_after"))
        ]
        metrics = [m for m in metrics if not m.endswith(".n")]
        pols = list(s.policy.unique())
        lines += [
            f"\n### Scenario: {sc}\n",
            "| metric | " + " | ".join(pols) + " |",
            "|---|" + "---|" * len(pols),
        ]
        for m in metrics:
            cells = []
            for p in pols:
                r = s[(s.policy == p) & (s.metric == m)]
                cells.append(
                    ""
                    if r.empty
                    else f"{r['mean'].iloc[0]:.3f} [{r['ci_lo'].iloc[0]:.3f}, {r['ci_hi'].iloc[0]:.3f}]"
                )
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
