"""Shared plotting helper. All figures go through save_fig."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FOOTER = "SYNTHETIC DATA. Not FixiHouse data."
FIGURES_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "figures")


def save_fig(fig, name, dpi=200):
    """Stamp the synthetic-data footer and save to figures/<name>.png."""
    fig.text(
        0.5, 0.01, FOOTER,
        ha="center", va="bottom", fontsize=7, fontstyle="italic", color="gray",
    )
    fig.subplots_adjust(bottom=max(fig.subplotpars.bottom, 0.08))
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
