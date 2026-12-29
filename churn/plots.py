"""Report figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titleweight": "bold",
})  # fmt: skip


def odds_ratio_plot(ors: pd.DataFrame, path: Path) -> None:
    d = ors.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    rows = range(len(d))
    ax.hlines(rows, d["ci_low"], d["ci_high"], color=BLUE, lw=2)
    ax.plot(d["odds_ratio"], rows, "o", color=BLUE, ms=9, mec="white", mew=1.5)
    ax.axvline(1, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.set_xscale("log")
    ticks = [0.2, 0.5, 1, 2, 3]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(rows, d.index)
    ax.tick_params(length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Odds ratio, 95% CI (log scale). Left of 1: lower churn. Right of 1: higher.")
    ax.set_title("Factors associated with churn, adjusted for each other")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def calibration_plot(cal: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    top = max(cal["predicted"].max(), cal["observed"].max()) + 0.08
    ax.plot([0, top], [0, top], color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.text(top * 0.6, top * 0.52, "Perfect calibration", color=MUTED)
    ax.plot(cal["predicted"], cal["observed"], "-o", color=BLUE, lw=2, ms=9, mec="white", mew=1.5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Predicted churn", ylabel="Observed churn")
    ax.tick_params(length=0)
    ax.set_title("Predicted vs observed churn, by risk decile (test set)")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
