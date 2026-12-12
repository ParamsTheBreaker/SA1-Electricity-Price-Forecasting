import os
import matplotlib.pyplot as plt
from .io import ensure_dir

FIG_DIR = "figs"

def set_style(font="DejaVu Sans", figsize=(10, 4), dpi=200):
    """
    Set global matplotlib style for the project.
    Call once at the top of a notebook or script.
    """
    plt.rcParams.update({
        "figure.figsize": figsize,
        "figure.dpi": 100,
        "savefig.dpi": dpi,
        "font.sans-serif": [font],
        "axes.unicode_minus": False,   # fix minus sign with non-default fonts
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, name, fig_dir=FIG_DIR, dpi=200, close=True):
    """
    Save a matplotlib figure to fig_dir/name.png and optionally close it.

    Args:
        fig: matplotlib Figure
        name: filename without extension, e.g. "fig03_acf"
        fig_dir: output directory
        dpi: resolution
        close: close the figure after saving to free memory

    Returns:
        saved file path
    """
    ensure_dir(fig_dir)
    path = os.path.join(fig_dir, f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    print(f"[saved] {path}")
    return path


def save_current_fig(name, fig_dir=FIG_DIR, dpi=200, close=True):
    """
    Save the current active figure. Useful inside notebooks.
    """
    return save_fig(plt.gcf(), name, fig_dir=fig_dir, dpi=dpi, close=close)