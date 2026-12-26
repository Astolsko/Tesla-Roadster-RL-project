"""One look for every graph: colours, quiet axes, and saving as PNG, PDF and CSV."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Colour-blind-safe series colours, always used in this order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK_2, GRID, SHADE = "#191919", "#666666", "#e4e4e4", "#d9dde2"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
MARKS = LinearSegmentedColormap.from_list("blue marks", ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"])      # each dark enough for a single dot
DIVERGING = LinearSegmentedColormap.from_list("blue to red", ["#257de0", "#efefef", "#ec4647"])
REFERENCE = dict(color=INK_2, lw=1.0, ls=(0, (5, 4)), zorder=2)   # targets and limits

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial"], "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "grid.color": GRID, "grid.linewidth": 0.7,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 0, "ytick.major.size": 0,
})


def save(fig, path: Path, data: pd.DataFrame) -> None:
    """Every graph is stored with exactly the numbers it shows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})     # the same numbers give the same file
    data.to_csv(path.with_suffix(".csv"), index=False)
    plt.close(fig)
