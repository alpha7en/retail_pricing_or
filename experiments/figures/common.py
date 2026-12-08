"""Shared publication figure styling and read-only data/runs loaders (Figs. 1-10, S1-S2)."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Sequence

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = REPO_ROOT / "data" / "runs"
DEFAULT_OUT = Path(__file__).resolve().parent / "out"

MM = 1.0 / 25.4
W_FULL = 160.0
W_WIDE = 155.0
W_SUB2 = 80.0
H_SUB2 = 58.0
H_ROW2 = 62.0
H_FULL_DIAG = 62.0
COR_W1 = 90.0


class C:
    """Achromatic structural base and muted Okabe-Ito accents."""

    black = "#000000"
    ink = "#1E1E1E"
    slate = "#5C5C5C"
    silver = "#A8A8A8"
    faint = "#EAEAEA"
    paper = "#F7F7F7"
    white = "#FFFFFF"

    blue = "#0072B2"
    green = "#009E73"
    amber = "#E69F00"
    vermilion = "#D55E00"
    purple = "#CC79A7"
    skyblue = "#56B4E9"

    cycle = [blue, green, amber, vermilion, purple, skyblue, ink, slate]


def runs_dir() -> Path:
    """Return directory holding archived benchmark runs (`data/runs/`, overridable via `RUNS`)."""
    env = os.environ.get("RUNS")
    return Path(env).expanduser().resolve() if env else DEFAULT_RUNS


def load_json(rel_path: str) -> dict[str, Any]:
    """Read a JSON file relative to `runs_dir()`."""
    path = runs_dir() / rel_path
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(rel_path: str) -> list[dict[str, Any]]:
    """Read a JSONL file relative to `runs_dir()`."""
    path = runs_dir() / rel_path
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_out_dir(description: str) -> Path:
    """Parse standard CLI arguments and return the target PDF output directory."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory for generated vector PDFs (default: experiments/figures/out/).",
    )
    args = parser.parse_args()
    return args.out_dir.expanduser().resolve()


def _available_fonts(candidates: Sequence[str]) -> list[str]:
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [name for name in candidates if name in have]


def use(size: float = 8.0) -> dict[str, Any]:
    """Configure Matplotlib for Computers & Operations Research serif vector output."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    fonts = _available_fonts(["STIX Two Text", "STIXGeneral", "TeX Gyre Termes", "Times New Roman"])
    if not fonts:
        fonts = ["STIXGeneral"]

    rc = {
        "font.family": "serif",
        "font.serif": fonts,
        "mathtext.fontset": "stix",
        "text.usetex": False,
        "font.size": float(size),
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.65,
        "lines.linewidth": 1.30,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.65,
        "hatch.linewidth": 0.55,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.edgecolor": C.ink,
        "axes.labelcolor": C.ink,
        "text.color": C.ink,
        "xtick.color": C.ink,
        "ytick.color": C.ink,
        "axes.prop_cycle": mpl.cycler(color=C.cycle),
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.35,
        "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.28,
        "figure.facecolor": C.white,
        "axes.facecolor": C.white,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.025,
        "figure.constrained_layout.w_pad": 0.025,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    mpl.rcParams.update(rc)
    return rc


def clean_ax(ax: plt.Axes) -> None:
    """Apply quiet journal axis styling: outward ticks, no top/right spines, no grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.spines["left"].set_color(C.ink)
    ax.spines["bottom"].set_color(C.ink)
    ax.tick_params(direction="out", width=0.65, length=2.6, colors=C.ink)
    ax.grid(False)


def figure(width_mm: float = W_SUB2, height_mm: float = H_SUB2, **kw: Any):
    """Create a figure at exact 1:1 print dimensions in millimeters."""
    kw.setdefault("layout", "constrained")
    fig, ax = plt.subplots(figsize=(width_mm * MM, height_mm * MM), **kw)
    if isinstance(ax, np.ndarray):
        for a in ax.ravel():
            clean_ax(a)
    else:
        clean_ax(ax)
    return fig, ax


def figure_sub2(height_mm: float = H_SUB2, **kw: Any):
    """Create an 80.0 mm subpanel for 1x2 or 2x2 grids."""
    return figure(width_mm=W_SUB2, height_mm=height_mm, **kw)


def figure_canvas(
    width_mm: float = W_FULL,
    height_mm: float = H_FULL_DIAG,
    xlim: tuple[float, float] = (0.0, 160.0),
    ylim: tuple[float, float] = (0.0, 62.0),
):
    """Create an exact-mm blank vector canvas for schematics."""
    with mpl.rc_context({"figure.constrained_layout.use": False}):
        fig = plt.figure(figsize=(width_mm * MM, height_mm * MM), facecolor=C.white)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def annotate_neutral(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float],
    xytext: tuple[float, float] | None = None,
    color: str = C.ink,
    fontsize: float = 7.0,
    ha: str = "center",
    va: str = "center",
    halo: bool = False,
    arrowprops: dict[str, Any] | None = None,
    **kw: Any,
):
    """Place a neutral-ink annotation (black, ink, slate, or silver)."""
    if halo:
        kw.setdefault(
            "path_effects",
            [patheffects.withStroke(linewidth=2.2, foreground=C.white)],
        )
    if xytext is None:
        return ax.text(xy[0], xy[1], text, color=color, fontsize=fontsize, ha=ha, va=va, **kw)
    return ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords=kw.pop("textcoords", "offset points"),
        color=color,
        fontsize=fontsize,
        ha=ha,
        va=va,
        arrowprops=arrowprops,
        **kw,
    )


def bracket_neutral(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    tick_h: float = 0.0,
    text: str = "",
    text_dy: float = 0.0,
    color: str = C.slate,
    fontsize: float = 6.8,
    lw: float = 0.7,
) -> None:
    """Draw a horizontal neutral bracket with an optional centered label."""
    ax.plot([x0, x0, x1, x1], [y - tick_h, y, y, y - tick_h], color=color, linewidth=lw, clip_on=False)
    if text:
        annotate_neutral(ax, text, (0.5 * (x0 + x1), y + text_dy), color=C.ink, fontsize=fontsize, va="bottom")


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = C.white,
    ec: str = C.ink,
    lw: float = 0.85,
    ls: str = "-",
    rad: float = 1.6,
    zorder: int = 2,
) -> None:
    """Add a rounded rectangle patch in millimeter canvas coordinates."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={rad}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    )


def arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = C.ink,
    lw: float = 0.85,
    ls: str = "-",
    hl: float = 3.4,
    hw: float = 1.9,
    rad: float = 0.0,
    shrink_a: float = 0.0,
    shrink_b: float = 0.0,
    zorder: int = 4,
) -> None:
    """Add a vector arrow in millimeter canvas coordinates."""
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle=f"-|>,head_length={hl},head_width={hw}",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            linestyle=ls,
            mutation_scale=1.0,
            shrinkA=shrink_a,
            shrinkB=shrink_b,
            zorder=zorder,
        )
    )


def assert_dr_and_perr(obj: object, label: str) -> None:
    """Verify quantized dynamic range (DR_q20 <= 20) and zero persistence error invariants."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = k.lower()
            if kl in ("dr_q20", "max_dr_q20", "max_dr_q20_max", "phys_dr_q20") and v is not None:
                if float(v) > 20.0 + 1e-9:
                    raise ValueError(f"{label}: {k}={v} exceeds 20.0 ceiling")
            if kl in ("p_err", "corollary1c_total_errors", "n_errors", "qpbo_p_err") and v is not None:
                if float(v) != 0.0:
                    raise ValueError(f"{label}: persistence error {k}={v} != 0")
            assert_dr_and_perr(v, label)
    elif isinstance(obj, list):
        for item in obj:
            assert_dr_and_perr(item, label)


def save_pdf(fig: plt.Figure, out_dir: Path, stem: str) -> Path:
    """Save figure as a vector PDF with TrueType Type-42 fonts and close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    w_mm, h_mm = fig.get_size_inches() / MM
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    print(f"saved {pdf_path.name} ({w_mm:.1f}x{h_mm:.1f} mm)")
    return pdf_path
