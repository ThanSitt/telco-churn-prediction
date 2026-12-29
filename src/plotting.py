"""One chart style for the whole project, plus a helper to save figures.

Colours come from a colour-blind-checked palette:
  BLUE   main colour, "stays" / lowers churn risk
  ORANGE second series
  AQUA   third series
  RED    raises churn risk (opposite of BLUE)
  GRAY   things we are NOT focusing on (de-emphasised)
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .config import FIGURES_DIR

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
RED = "#ec4647"
GRAY = "#c2c2c2"

INK = "#191919"        # main text
INK_SOFT = "#666666"   # axis labels, subtitles
GRID = "#e7e7e7"       # gridlines (very light)
AXIS = "#c2c2c2"       # axis lines

# Light-to-dark blue, for "more = darker" (used in confusion matrices).
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f2f8ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96"]
)


def use_style():
    """Apply the project chart style to every matplotlib figure."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_SOFT,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.labelcolor": INK_SOFT,
    })


def reference_line(ax, value, label, axis="x"):
    """Dashed grey line for a reference value (an average, a threshold...)."""
    style = dict(color=INK_SOFT, linestyle=(0, (6, 4)), linewidth=1.2, zorder=3)
    if axis == "x":
        ax.axvline(value, **style)
        ax.text(value, 1.01, f" {label}", transform=ax.get_xaxis_transform(),
                color=INK_SOFT, fontsize=8.5, va="bottom", ha="center")
    else:
        ax.axhline(value, **style)
        ax.text(1.0, value, f" {label}", transform=ax.get_yaxis_transform(),
                color=INK_SOFT, fontsize=8.5, va="center", ha="left")


def save(fig, name):
    """Save a figure as reports/figures/<name>.png."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"saved -> reports/figures/{path.name}")
