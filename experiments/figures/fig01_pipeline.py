"""Figure 1: End-to-end algorithmic pipeline for signed multi-period retail pricing (Sec. 1).

Generates `fig01_pipeline.pdf` (160.0 x 64.0 mm) in `experiments/figures/out/`.
Usage: python -I experiments/figures/fig01_pipeline.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

TINT_GREEN = "#F4FAF7"
TINT_BLUE = "#F3F8FC"
TINT_PURPLE = "#FBF5F9"


def _draw_signed_graph_glyph(ax, cx: float, cy: float) -> None:
    pts = [
        (cx - 5.0, cy + 3.0),
        (cx + 5.0, cy + 3.0),
        (cx + 5.0, cy - 3.0),
        (cx - 5.0, cy - 3.0),
    ]
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=cm.C.ink, linewidth=0.75, zorder=4)
    ax.plot([pts[0][0], pts[2][0]], [pts[0][1], pts[2][1]], color=cm.C.slate, linewidth=0.75, linestyle="--", zorder=4)
    for px, py in pts:
        ax.plot(
            [px],
            [py],
            marker="o",
            markersize=2.8,
            markerfacecolor=cm.C.white,
            markeredgecolor=cm.C.ink,
            markeredgewidth=0.75,
            zorder=5,
        )
    cm.annotate_neutral(ax, r"$-$", (cx, cy + 4.7), color=cm.C.ink, fontsize=6.6)
    cm.annotate_neutral(ax, r"$+$", (cx + 1.8, cy - 0.1), color=cm.C.slate, fontsize=6.6, halo=True)


def _draw_compression_bar(ax, x: float, y: float, w: float, h: float) -> None:
    cm.rounded_box(ax, x, y, w, h, fc=cm.C.faint, ec=cm.C.silver, lw=0.55, rad=0.6, zorder=4)
    core_w = w * 0.24
    cm.rounded_box(ax, x + w - core_w, y, core_w, h, fc=cm.C.green, ec=cm.C.green, lw=0.55, rad=0.6, zorder=5)


def build_fig01(out_dir: Path) -> Path:
    cm.use(size=8.0)
    W, H = cm.W_FULL, 64.0
    fig, ax = cm.figure_canvas(width_mm=W, height_mm=H, xlim=(0.0, W), ylim=(0.0, H))
    mid_y = 32.0

    x0, w0 = 1.0, 27.5
    y0, h0 = 9.0, 46.0
    cm.rounded_box(ax, x0, y0, w0, h0, fc=cm.C.paper, ec=cm.C.slate, lw=0.80, rad=1.8)
    cm.annotate_neutral(ax, "POS Pricing Core", (x0 + w0 / 2, y0 + h0 - 4.2), color=cm.C.ink, fontsize=7.6, fontweight="bold")
    ax.plot([x0 + 2.4, x0 + w0 - 2.4], [y0 + h0 - 7.4, y0 + h0 - 7.4], color=cm.C.silver, lw=0.5, zorder=3)

    _draw_signed_graph_glyph(ax, x0 + w0 / 2, y0 + 30.2)
    cm.annotate_neutral(ax, r"Signed $Q_{ij},\,P_{ij}$", (x0 + w0 / 2, y0 + 22.4), color=cm.C.slate, fontsize=6.8)
    cm.annotate_neutral(ax, r"$\max\;\pi^\top z + z^\top P z$", (x0 + w0 / 2, y0 + 15.6), color=cm.C.ink, fontsize=7.0)
    cm.annotate_neutral(ax, r"$z \in (\Delta_K)^{MT},\; Az \leq b$", (x0 + w0 / 2, y0 + 10.0), color=cm.C.slate, fontsize=6.8)
    cm.annotate_neutral(ax, r"Menu $\lambda_{\mathrm{menu}}$, dip $\Gamma$", (x0 + w0 / 2, y0 + 4.4), color=cm.C.slate, fontsize=6.8)

    cm.arrow(ax, x0 + w0 + 0.5, mid_y, 43.0, mid_y, hl=3.6, hw=2.0)
    cm.annotate_neutral(ax, "DW map", (36.0, mid_y + 6.6), color=cm.C.slate, fontsize=6.5)
    cm.annotate_neutral(ax, r"$z = e_0{+}A_K u$", (36.0, mid_y + 2.5), color=cm.C.ink, fontsize=6.5)

    x1, w1 = 43.5, 37.5
    y1, h1 = 6.0, 52.0
    cm.rounded_box(ax, x1, y1, w1, h1, fc=TINT_GREEN, ec=cm.C.green, lw=0.95, rad=2.0)
    cm.annotate_neutral(ax, "Exact Persistence Reduction", (x1 + w1 / 2, y1 + h1 - 4.2), color=cm.C.ink, fontsize=7.6, fontweight="bold")

    cm.rounded_box(ax, x1 + 2.2, y1 + 31.2, w1 - 4.4, 13.2, fc=cm.C.white, ec=cm.C.silver, lw=0.65, rad=1.2, zorder=3)
    cm.annotate_neutral(ax, "Guarded QPBO-P / NBB-DW", (x1 + w1 / 2, y1 + 40.6), color=cm.C.ink, fontsize=7.0, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, r"$\lfloor S_{\mathrm{cap}} c_{uv}\rfloor,\;\; p_{\mathrm{err}} \equiv 0$", (x1 + w1 / 2, y1 + 34.8), color=cm.C.slate, fontsize=6.8, zorder=4)

    cm.rounded_box(ax, x1 + 2.2, y1 + 15.6, w1 - 4.4, 13.2, fc=cm.C.white, ec=cm.C.silver, lw=0.65, rad=1.2, zorder=3)
    cm.annotate_neutral(ax, "RLT-1 & DW Lifting", (x1 + w1 / 2, y1 + 25.0), color=cm.C.ink, fontsize=7.0, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, r"$O(M T^2 K^2)$ temporal cuts", (x1 + w1 / 2, y1 + 19.2), color=cm.C.slate, fontsize=6.8, zorder=4)

    _draw_compression_bar(ax, x1 + 3.6, y1 + 9.4, w1 - 7.2, 2.8)
    cm.annotate_neutral(ax, r"$N_{\mathrm{DW}} \longrightarrow N_{\mathrm{core}}$ (Sec. 3, 5)", (x1 + w1 / 2, y1 + 4.4), color=cm.C.ink, fontsize=6.8)

    cm.arrow(ax, x1 + w1 + 0.4, mid_y, 84.8, mid_y, hl=3.6, hw=2.0)

    rx_c, ry_c = 95.8, mid_y
    hx, hy, hw = 10.6, 13.8, 4.6
    hexagon = Polygon(
        [
            (rx_c - hx, ry_c),
            (rx_c - hw, ry_c + hy),
            (rx_c + hw, ry_c + hy),
            (rx_c + hx, ry_c),
            (rx_c + hw, ry_c - hy),
            (rx_c - hw, ry_c - hy),
        ],
        closed=True,
        facecolor=cm.C.paper,
        edgecolor=cm.C.ink,
        linewidth=0.85,
        zorder=3,
    )
    ax.add_patch(hexagon)
    cm.annotate_neutral(ax, "Router", (rx_c, ry_c + 7.2), color=cm.C.ink, fontsize=7.2, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, r"$\mathrm{rank}_{\mathrm{cent}}(P)$", (rx_c, ry_c + 1.2), color=cm.C.ink, fontsize=6.9, zorder=4)
    cm.annotate_neutral(ax, r"$d,\; N_{\mathrm{core}},\; T$", (rx_c, ry_c - 5.8), color=cm.C.slate, fontsize=6.8, zorder=4)

    bx, bw = 120.8, 38.0
    bh = 16.0
    y_top, y_mid, y_bot = 45.0, 24.0, 3.0
    yc_top, yc_mid, yc_bot = y_top + bh / 2, y_mid + bh / 2, y_bot + bh / 2

    ax.plot([rx_c, rx_c, bx - 0.6], [ry_c + hy, yc_top, yc_top], color=cm.C.ink, lw=0.80, zorder=2)
    cm.arrow(ax, bx - 2.2, yc_top, bx - 0.3, yc_top, lw=0.80, hl=3.6, hw=2.0)
    cm.annotate_neutral(ax, r"$d \leq 0.20$", (108.5, yc_top + 4.4), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, r"$M \leq 50$", (108.5, yc_top - 3.6), color=cm.C.slate, fontsize=6.6)

    cm.arrow(ax, rx_c + hx, yc_mid, bx - 0.3, yc_mid, lw=0.80, hl=3.6, hw=2.0)
    cm.annotate_neutral(ax, r"$d > 0.20$", (113.6, yc_mid + 4.4), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, "dense core", (113.6, yc_mid - 3.6), color=cm.C.slate, fontsize=6.6)

    ax.plot([rx_c, rx_c, bx - 0.6], [ry_c - hy, yc_bot, yc_bot], color=cm.C.ink, lw=0.80, zorder=2)
    cm.arrow(ax, bx - 2.2, yc_bot, bx - 0.3, yc_bot, lw=0.80, hl=3.6, hw=2.0)
    cm.annotate_neutral(ax, r"Large $M\!\times\!T$", (108.5, yc_bot + 4.4), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, "MILP wall", (108.5, yc_bot - 3.6), color=cm.C.slate, fontsize=6.6)

    cm.rounded_box(ax, bx, y_top, bw, bh, fc=TINT_BLUE, ec=cm.C.blue, lw=0.95, rad=1.6)
    cm.annotate_neutral(ax, "HiGHS-Stair (Sec. 4)", (bx + bw / 2, y_top + 12.2), color=cm.C.ink, fontsize=7.3, fontweight="bold")
    cm.annotate_neutral(ax, r"$\mathrm{conv}(\Delta_K \times \Delta_K)$ + RLT-1", (bx + bw / 2, y_top + 7.2), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, "Exact sparse MILP", (bx + bw / 2, y_top + 2.8), color=cm.C.slate, fontsize=6.6)

    cm.rounded_box(ax, bx, y_mid, bw, bh, fc=TINT_PURPLE, ec=cm.C.purple, lw=0.95, rad=1.6)
    cm.annotate_neutral(ax, "Dense Dual Bounds (Sec. 4)", (bx + bw / 2, y_mid + 12.4), color=cm.C.ink, fontsize=7.2, fontweight="bold")
    cm.annotate_neutral(ax, r"Stair-1 ($r\!\geq\!3$) / DW SDP+TRI ($r\!\leq\!2$)", (bx + bw / 2, y_mid + 7.4), color=cm.C.ink, fontsize=6.5)
    cm.annotate_neutral(ax, r"Dual-valid bounds & QCR", (bx + bw / 2, y_mid + 2.8), color=cm.C.slate, fontsize=6.6)

    cm.rounded_box(ax, bx, y_bot, bw, bh, fc=TINT_BLUE, ec=cm.C.blue, lw=0.95, ls="--", rad=1.6)
    cm.annotate_neutral(ax, "CT2D + AL-Window (Sec. 6)", (bx + bw / 2, y_bot + 12.2), color=cm.C.ink, fontsize=7.3, fontweight="bold")
    cm.annotate_neutral(ax, r"$c^{\mathrm{eff}} = c_{\mathcal{W}} + Q_{\mathrm{sym},\mathcal{W}\mathcal{F}}\,\bar{u}_{\mathcal{F}}$", (bx + bw / 2, y_bot + 7.2), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, "Context-preserving windows", (bx + bw / 2, y_bot + 2.8), color=cm.C.slate, fontsize=6.6)

    return cm.save_pdf(fig, out_dir, "fig01_pipeline")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 1 (end-to-end algorithmic pipeline).")
    build_fig01(out_dir)


if __name__ == "__main__":
    main()
