"""Shared style, colours and helpers for every figure of the Bragg-onion paper.

All figures are made by scripts/paper/make_paper_figures.py with this module and
styles/bragg_onion_paper.mplstyle, so that fonts, line widths, colours and panel labels
are identical across the main text and the Supporting Information.
"""
from __future__ import annotations

import datetime as _dt
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
STYLE = REPO / "styles" / "bragg_onion_paper.mplstyle"

MM = 1 / 25.4
WIDTH_DOUBLE = 170 * MM   # Wiley double-column / full text width
WIDTH_SINGLE = 85 * MM    # Wiley single column

# Design wavelength -> colour (spectral order, used for every lambda_0 in every figure)
LAMBDA_COLOURS = {
    380: "#6A3D9A", 470: "#1F5FA8", 540: "#17A2B8", 580: "#2CA02C",
    620: "#B5A900", 680: "#E6A100", 760: "#E2591E", 850: "#A50F15",
}
# Index-contrast classes of the FDTD calculations
CONTRAST_COLOURS = {"low": "#56B4E9", "middle": "#E69F00", "high": "#009E73", "ultra-high": "#CC79A7"}
GREY = "0.45"
INTACT_LS, HOLLOW_LS = "-", (0, (4, 1.6))
PANEL_LABEL_SIZE = 8.5


def use_style() -> None:
    plt.style.use(STYLE)


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.0, **kw) -> None:
    """Bold lower-case panel letter in the top-left corner, outside the axes (Wiley style)."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE, fontweight="bold",
            ha="right", va="bottom", **kw)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def save(fig, path: Path, script: str, inputs: list[str]) -> None:
    """Save a vector PDF (fonts embedded as TrueType) whose metadata names script and inputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "Title": path.stem,
        "Author": "Rocca Schwarz, Steiner, Dodero, Saba",
        "Subject": f"Colour limits of Bragg onions; made by {script} (repo commit {git_commit()})",
        "Keywords": "; ".join(inputs),
        "Creator": "github.com/Photonsneverrest/mie_bragg_onion scripts/paper/make_paper_figures.py",
        "CreationDate": _dt.datetime.now(_dt.timezone.utc),
    }
    fig.savefig(path, metadata=meta)
    plt.close(fig)
