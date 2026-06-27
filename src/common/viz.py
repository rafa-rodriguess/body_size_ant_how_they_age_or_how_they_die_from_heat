"""
src/common/viz.py
=================
Shared matplotlib/seaborn theme for all figures across Papers 1, 2 and 3.

Applying a single theme ensures visual consistency across the three
manuscripts (same font sizes, line weights, colour palette, and figure
dimensions), which matters when the three papers reference each other's
figures.

Functions
---------
apply_theme()           Apply the global rcParams theme (call once per session).
species_colors(df)      Map species rows to subfamily colours.
save_fig(fig, name)     Save a figure to outputs/figures/ at publication dpi.
panel_labels(axes)      Add A, B, C… labels to a multi-panel figure.

Constants
---------
FIGSIZE_SINGLE          (width, height) for a single-panel figure.
FIGSIZE_WIDE            For wide two-column layouts.
FIGSIZE_TALL            For portrait multi-panel figures (e.g. 3-row).
DPI                     Resolution for saved figures (300 for publication).

Author : ant_survival pipeline
Date   : 2026-06-24
"""

from __future__ import annotations

import string
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.common.taxonomy import SUBFAMILY_ORDER, SUBFAMILY_PALETTE

# ---------------------------------------------------------------------------
# Figure size presets (inches)
# ---------------------------------------------------------------------------

FIGSIZE_SINGLE: tuple[float, float] = (5.0, 4.0)
FIGSIZE_WIDE:   tuple[float, float] = (8.0, 4.0)
FIGSIZE_TALL:   tuple[float, float] = (5.0, 9.0)
DPI: int = 300

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent       # src/common/
_PAPER_ROOT = _HERE.parent.parent             # paper/
_FIG_DIR = _PAPER_ROOT / "outputs" / "figures"
_TAB_DIR = _PAPER_ROOT / "outputs" / "tables"


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------


def apply_theme() -> None:
    """Apply the shared publication-quality matplotlib theme.

    Call once at the top of each script or notebook before creating any
    figures.  Settings follow Nature/Ecology Letters style guidelines
    (8 pt body font, no top/right spines, grey grid on y-axis only).
    """
    mpl.rcParams.update(
        {
            # Font
            "font.family":        "sans-serif",
            "font.sans-serif":    ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size":          8,
            "axes.titlesize":     9,
            "axes.labelsize":     8,
            "xtick.labelsize":    7,
            "ytick.labelsize":    7,
            "legend.fontsize":    7,
            # Spines
            "axes.spines.top":    False,
            "axes.spines.right":  False,
            # Grid
            "axes.grid":          True,
            "axes.grid.axis":     "y",
            "grid.color":         "#E0E0E0",
            "grid.linewidth":     0.6,
            # Lines and markers
            "lines.linewidth":    1.2,
            "lines.markersize":   5,
            "patch.linewidth":    0.8,
            # Figure
            "figure.dpi":         120,        # screen preview
            "savefig.dpi":        DPI,
            "savefig.bbox":       "tight",
            "figure.facecolor":   "white",
            "axes.facecolor":     "white",
        }
    )


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------


def subfamily_color(subfamily: str) -> str:
    """Return the hex colour string for a given subfamily name.

    Parameters
    ----------
    subfamily : str
        One of the five subfamily names in ``SUBFAMILY_ORDER``.

    Returns
    -------
    str
        Hex colour string.  Falls back to ``"#888888"`` for unknown names.
    """
    return SUBFAMILY_PALETTE.get(subfamily, "#888888")


def species_colors(df: "pd.DataFrame") -> list[str]:  # noqa: F821
    """Map each row of *df* to its subfamily colour.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a column ``SF`` (subfamily name).

    Returns
    -------
    list[str]
        One hex colour per row.
    """
    return [subfamily_color(sf) for sf in df["SF"]]


def subfamily_legend_handles() -> list:
    """Return a list of matplotlib Patch handles for a subfamily legend.

    Returns
    -------
    list of matplotlib.patches.Patch
    """
    from matplotlib.patches import Patch

    return [
        Patch(facecolor=SUBFAMILY_PALETTE[sf], label=sf)
        for sf in SUBFAMILY_ORDER
        if sf in SUBFAMILY_PALETTE
    ]


# ---------------------------------------------------------------------------
# Panel labels
# ---------------------------------------------------------------------------


def panel_labels(
    axes: list,
    labels: list[str] | None = None,
    x: float = -0.18,
    y: float = 1.05,
    fontsize: int = 10,
    fontweight: str = "bold",
) -> None:
    """Add uppercase letter labels (A, B, C…) to a sequence of axes.

    Parameters
    ----------
    axes : list of matplotlib.axes.Axes
        The panels to label, in order.
    labels : list of str, optional
        Custom labels.  Defaults to ``["A", "B", "C", …]``.
    x, y : float
        Label position in axes-fraction coordinates.
    fontsize : int
        Font size for panel labels.
    fontweight : str
        Font weight (default ``"bold"``).
    """
    if labels is None:
        labels = list(string.ascii_uppercase[: len(axes)])
    for ax, label in zip(axes, labels):
        ax.text(
            x, y, label,
            transform=ax.transAxes,
            fontsize=fontsize,
            fontweight=fontweight,
            va="top",
            ha="right",
        )


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------


def save_fig(fig: "plt.Figure", name, subdir: str = "") -> Path:  # noqa: F821
    """Save *fig* to ``outputs/figures/[subdir/]name.pdf`` and ``.png``.

    Creates the directory if needed.  Saves both a vector PDF (for
    submission) and a raster PNG (for quick preview).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str or Path
        Base filename without extension (e.g. ``"fig1_km_curves"``) OR a
        full Path object. When a full Path is provided, the directory and
        stem are extracted automatically (``subdir`` is ignored).
    subdir : str, optional
        Optional subdirectory inside ``outputs/figures/``
        (e.g. ``"paper1"``). Ignored when *name* is a full Path.

    Returns
    -------
    Path
        Path to the saved PDF.
    """
    name = Path(name)
    if name.is_absolute() or len(name.parts) > 1:
        # Full path provided — use directory and stem directly
        target_dir = name.parent
        stem       = name.stem  # strips any extension
    else:
        target_dir = _FIG_DIR / subdir if subdir else _FIG_DIR
        stem       = name.stem if name.suffix else str(name)

    target_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = target_dir / f"{stem}.pdf"
    png_path = target_dir / f"{stem}.png"

    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=DPI)

    print(f"[viz] Saved: {pdf_path}")
    return pdf_path
