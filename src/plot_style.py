"""Shared chart style for every figure in the project (EDA, evaluation, explainability).

One place for colours and fonts, so the report and the demo's "Model report" tab look consistent.
Colours: validated categorical slots (blue = stay, orange = churn); recessive grey axes and grid.
"""
from __future__ import annotations

from pathlib import Path

import sys

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")  # scripts render straight to files; notebooks keep inline display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src import config  # noqa: E402

STAY = "#257de0"  # not churn
CHURN = "#f47230"  # churn — also the project accent colour
NEUTRAL = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# Diverging blue <-> grey <-> red for correlations (gray midpoint = "no relationship")
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#c22f30"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])


def apply_style() -> None:
    """Set matplotlib defaults: thin marks, recessive grid, readable type."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
            "lines.linewidth": 2,
        }
    )


def save(fig: plt.Figure, name: str) -> Path:
    """Save a figure as reports/figures/<name>.png and return the path."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    return path
