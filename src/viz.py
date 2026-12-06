"""One chart style for every figure in the report (colour-blind-safe palette, light grid)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

# Categorical colours in a fixed order: series 1 is always blue, series 2 orange, ...
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE = PALETTE[0]
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (9, 4),
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "axes.prop_cycle": cycler(color=PALETTE),
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK_SOFT,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "text.color": INK,
        }
    )


def money(value: float, _pos=None) -> str:
    """Format pounds compactly, e.g. 1234567 -> £1.2M."""
    for divisor, unit in ((1e6, "M"), (1e3, "K")):
        if abs(value) >= divisor:
            return f"£{value / divisor:,.1f}{unit}"
    return f"£{value:,.0f}"


MONEY_AXIS = mticker.FuncFormatter(money)
COUNT_AXIS = mticker.StrMethodFormatter("{x:,.0f}")


def use_x_grid(ax) -> None:
    """Horizontal bar charts are read along x, so show vertical grid lines only."""
    ax.grid(False)
    ax.grid(True, axis="x")


def save_fig(fig, folder: Path, name: str, show: bool = True) -> Path:
    """Save a figure as PNG (for the report) and show it in the notebook."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    if show:
        plt.show()
    plt.close(fig)
    return path
