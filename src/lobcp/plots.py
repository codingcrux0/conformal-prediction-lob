"""Figures (matplotlib, PNG). Colours are the validated, colour-blind-safe slots 1-3."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data.synthetic import STEP_SECONDS  # noqa: E402
from .metrics import rolling  # noqa: E402

# Validated categorical slots 1-3 (safe for colour-blind readers in any pairing).
COLORS = {"shift_aware": "#2a78d6", "ks_retrain": "#eb6834", "static": "#1baf7a"}
LABELS = {
    "ph_retrain": "Page-Hinkley retrain",
    "periodic": "Periodic retrain",
    "aci_only": "ACI only (no refit)",
    "shift_aware": "Shift-aware (ours)",
    "ks_retrain": "KS-triggered retrain",
    "static": "Static",
}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ROLL = 600  # 1-minute rolling window

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
    }
)


def _shift_lines(ax, shifts, start, names):
    for s, name in zip(shifts, names):
        x = (s - start) * STEP_SECONDS / 60
        ax.axvline(x, color=MUTED, lw=1, ls="--")
        ax.text(
            x,
            1.0,
            f" {name} shift",
            transform=ax.get_xaxis_transform(),
            va="top",
            ha="left",
            color=MUTED,
            fontsize=9,
        )


def timeline(tr, events: list[dict], out: Path) -> None:
    """Rolling accuracy and coverage through both shifts, with our reactions marked.
    ``tr`` maps "y", "start", "end", "shifts" and "<policy>.pred/.covered" to arrays."""
    y, start, end = tr["y"], int(tr["start"]), int(tr["end"])
    shifts = tr["shifts"]
    idx = np.arange(start, end)
    minutes = (idx - start) * STEP_SECONDS / 60
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    for name in ("static", "ks_retrain", "shift_aware"):
        acc = rolling((tr[f"{name}.pred"][idx] == y[idx]).astype(float), ROLL)
        cov = rolling(tr[f"{name}.covered"][idx].astype(float), ROLL)
        for ax, series in zip(axes, (acc, cov)):
            ax.plot(minutes, series, color=COLORS[name], lw=2, label=LABELS[name])
    axes[1].axhline(0.9, color=INK, lw=1, ls=":")
    axes[1].text(0.2, 0.905, "90% target", color=INK, fontsize=9, va="bottom")
    names = ["covariate", "concept"][: len(shifts)]
    for ax in axes:
        _shift_lines(ax, shifts, start, names)
    for e in events:
        if e["type"] in ("refit", "reweight"):
            x = (e["t"] - start) * STEP_SECONDS / 60
            filled = e["type"] == "reweight" or e.get("kept") == "new"
            axes[0].plot(
                [x],
                [0.04],
                transform=axes[0].get_xaxis_transform(),
                marker="o" if e["type"] == "reweight" else "^",
                ms=9,
                color=COLORS["shift_aware"] if filled else SURFACE,
                mec=COLORS["shift_aware"],
                mew=2,
                zorder=5,
            )
    axes[0].set_title(
        "Rolling 1-minute accuracy (lines coincide until a policy swaps its model)\n"
        "our reactions: ● reweight   ▲ refit adopted   △ refit tried, old model kept",
        fontsize=10,
    )
    axes[0].set_ylabel("accuracy")
    axes[1].set_title("Rolling 1-minute coverage of the 90% prediction sets")
    axes[1].set_ylabel("coverage")
    axes[1].set_xlabel("minutes since live start")
    axes[1].legend(loc="lower left", ncols=3)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def bars(summary: pd.DataFrame, out: Path) -> None:
    """Per-policy means with 95% bootstrap CIs on the 'both' scenario."""
    s = summary[summary.scenario == "both"]
    pols = ["static", "aci_only", "periodic", "ph_retrain", "ks_retrain", "shift_aware"]
    panels = [
        ("concept_after.accuracy", "Accuracy after\nthe harmful shift"),
        ("all.coverage", "Coverage, whole stream\n(target 0.90, dotted)"),
        ("refits", "Refit attempts\nper run"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (metric, title) in zip(axes, panels):
        r = s[s.metric == metric].set_index("policy").reindex(pols)
        ypos = np.arange(len(pols))
        colors = [COLORS.get(p, "#b5b3ac") for p in pols]
        ax.barh(ypos, r["mean"], color=colors, height=0.6)
        ax.errorbar(
            r["mean"],
            ypos,
            xerr=[r["mean"] - r["ci_lo"], r["ci_hi"] - r["mean"]],
            fmt="none",
            ecolor=INK,
            elinewidth=1,
            capsize=3,
        )
        for yp, v, hi in zip(ypos, r["mean"], r["ci_hi"]):
            ax.text(hi, yp, f"  {v:.2f}", va="center", color=INK, fontsize=9)
        ax.set_yticks(ypos, [LABELS[p] for p in pols])
        ax.set_xlim(right=ax.get_xlim()[1] * 1.12)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        if metric == "all.coverage":
            ax.axvline(0.9, color=INK, lw=1, ls=":")
            ax.set_xlim(0.6, 0.97)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
