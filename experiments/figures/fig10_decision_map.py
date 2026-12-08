"""Figure 10: Operating-regime and solver-selection decision map (Sec. 7.2).

Generates `fig10_decision_map.pdf` (160.0 x 68.0 mm) in `experiments/figures/out/`.
Usage: python -I experiments/figures/fig10_decision_map.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

TINT_BLUE = "#F3F8FC"
TINT_GREEN = "#F4FAF7"
TINT_PURPLE = "#FBF5F9"
TINT_FROZEN = "#F4F4F4"


def _draw_sparse_glyph(ax, cx: float, cy: float) -> None:
    pts = [
        (cx - 8.0, cy + 2.4),
        (cx - 2.2, cy + 3.2),
        (cx + 3.5, cy + 1.8),
        (cx + 8.0, cy - 1.6),
        (cx - 4.8, cy - 2.6),
        (cx + 1.4, cy - 2.8),
    ]
    for a, b in ((0, 1), (1, 4), (2, 3)):
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=cm.C.blue, linewidth=0.90, zorder=4)
    for px, py in pts:
        ax.plot([px], [py], marker="o", markersize=2.8, markerfacecolor=cm.C.white, markeredgecolor=cm.C.ink, markeredgewidth=0.75, zorder=5)


def _draw_nbb_calendar_glyph(ax, x0: float, y0: float) -> None:
    cw, ch, gap = 3.1, 3.0, 0.7
    pattern = [[1, 0, 1, 0], [0, 1, 0, 1]]
    for r in range(2):
        for c in range(4):
            cx = x0 + c * (cw + gap)
            cy = y0 + r * (ch + 0.8)
            active = pattern[r][c] == 1
            ax.add_patch(
                Rectangle(
                    (cx, cy), cw, ch,
                    facecolor=cm.C.green if active else cm.C.white,
                    edgecolor=cm.C.green if active else cm.C.slate,
                    linewidth=0.65,
                    zorder=4,
                )
            )
            if c < 3:
                ax.plot([cx + cw, cx + cw + gap], [cy + ch / 2, cy + ch / 2], color=cm.C.slate, linewidth=0.65, zorder=3)


def _draw_ct2d_mini_glyph(ax, x0: float, y0: float) -> None:
    cw, ch = 2.7, 2.5
    for r in range(3):
        for c in range(4):
            in_w = (1 <= c <= 2) and (0 <= r <= 1)
            ax.add_patch(
                Rectangle(
                    (x0 + c * cw, y0 + r * ch), cw, ch,
                    facecolor="#DDECF6" if in_w else TINT_FROZEN,
                    edgecolor=cm.C.silver,
                    linewidth=0.40,
                    hatch="" if in_w else "///",
                    zorder=4,
                )
            )
    ax.add_patch(Rectangle((x0 + 1 * cw, y0), 2 * cw, 2 * ch, facecolor="none", edgecolor=cm.C.blue, linewidth=1.05, zorder=5))


def _draw_frustrated_clique_glyph(ax, cx: float, cy: float) -> None:
    pts = [
        (cx - 4.4, cy + 2.8),
        (cx + 4.4, cy + 2.8),
        (cx + 5.0, cy - 1.6),
        (cx, cy - 3.8),
        (cx - 5.0, cy - 1.6),
    ]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            ls = "--" if (i + j) % 2 == 1 else "-"
            ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=cm.C.slate, linewidth=0.55, linestyle=ls, zorder=4)
    for px, py in pts:
        ax.plot([px], [py], marker="o", markersize=2.5, markerfacecolor=cm.C.white, markeredgecolor=cm.C.ink, markeredgewidth=0.75, zorder=5)
    cm.arrow(ax, cx - 4.6, cy + 3.6, cx + 4.6, cy + 3.6, color=cm.C.ink, lw=0.80, hl=2.6, hw=1.5, rad=-0.35, zorder=6)


def build_fig10(out_dir: Path) -> Path:
    cm.use(size=8.0)
    W, H = cm.W_FULL, 68.0
    fig, ax = cm.figure_canvas(width_mm=W, height_mm=H, xlim=(0.0, W), ylim=(0.0, H))

    ax_x0, ax_x1 = 11.0, 158.8
    ax_y0, ax_y1 = 10.0, 66.8
    div1_x, div2_x, mid_y = 46.2, 104.8, 39.0

    cm.arrow(ax, ax_x0, ax_y0, ax_x1, ax_y0, color=cm.C.ink, lw=0.80, hl=3.6, hw=2.0, zorder=4)
    cm.arrow(ax, ax_x0, ax_y0, ax_x0, ax_y1, color=cm.C.ink, lw=0.80, hl=3.6, hw=2.0, zorder=4)

    ax.plot([div1_x, div1_x], [ax_y0 - 1.0, ax_y1 - 0.6], color=cm.C.silver, lw=0.75, ls="--", zorder=1)
    ax.plot([div2_x, div2_x], [ax_y0 - 1.0, ax_y1 - 0.6], color=cm.C.silver, lw=0.75, ls="--", zorder=1)
    ax.plot([ax_x0 - 1.2, ax_x0 + 0.6], [mid_y, mid_y], color=cm.C.ink, lw=0.75, zorder=4)

    cm.annotate_neutral(ax, r"Sparse ($d \leq 0.20$)", (28.6, 6.7), color=cm.C.ink, fontsize=6.7)
    cm.annotate_neutral(ax, "Dense / Coupled", (75.5, 6.7), color=cm.C.ink, fontsize=6.7)
    cm.annotate_neutral(ax, r"Large $M\!\times\!T$ (MILP wall)", (132.8, 6.7), color=cm.C.ink, fontsize=6.7)
    cm.annotate_neutral(ax, "Scale and coupling complexity", (84.9, 2.5), color=cm.C.ink, fontsize=7.2, fontweight="bold")

    cm.annotate_neutral(ax, "Subproblem & horizon structure", (2.8, 38.4), color=cm.C.ink, fontsize=7.0, fontweight="bold", rotation=90)
    cm.annotate_neutral(ax, "Unbounded / single-period", (7.4, 24.5), color=cm.C.slate, fontsize=6.3, rotation=90)
    cm.annotate_neutral(ax, r"Temporal ($T\!\geq\!4$) / bounded", (7.4, 52.8), color=cm.C.slate, fontsize=6.3, rotation=90)

    # Regime 1: Sparse / small -> HiGHS-Stair
    r1_x, r1_w, r1_y, r1_h = 12.8, 31.6, 12.2, 53.6
    cm.rounded_box(ax, r1_x, r1_y, r1_w, r1_h, fc=TINT_BLUE, ec=cm.C.blue, lw=0.95, rad=1.8, zorder=2)
    cx1 = r1_x + r1_w / 2
    cm.annotate_neutral(ax, r"Sparse ($d\!\leq\!0.20$) /", (cx1, 63.1), color=cm.C.slate, fontsize=6.4, zorder=4)
    cm.annotate_neutral(ax, r"small ($M\!\leq\!50$)", (cx1, 59.3), color=cm.C.slate, fontsize=6.4, zorder=4)
    cm.annotate_neutral(ax, "Monolithic", (cx1, 54.4), color=cm.C.ink, fontsize=7.3, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, "HiGHS-Stair", (cx1, 50.2), color=cm.C.ink, fontsize=7.3, fontweight="bold", zorder=4)
    _draw_sparse_glyph(ax, cx1, 42.2)
    cm.annotate_neutral(ax, r"$T\!=\!1$: 0.86–3.24 s", (cx1, 34.0), color=cm.C.ink, fontsize=6.7, zorder=4)
    cm.annotate_neutral(ax, r"100% opt.; binary ($d\!=\!0.15$)", (cx1, 29.0), color=cm.C.slate, fontsize=6.4, zorder=4)
    ax.plot([r1_x + 2.5, r1_x + r1_w - 2.5], [25.0, 25.0], color=cm.C.silver, lw=0.55, zorder=3)
    cm.annotate_neutral(ax, "Single-thread HiGHS", (cx1, 21.0), color=cm.C.slate, fontsize=6.5, zorder=4)
    cm.annotate_neutral(ax, r"$d\!<\!0.10$: add QPBO-P", (cx1, 16.0), color=cm.C.slate, fontsize=6.5, zorder=4)

    # Regime 3: Multi-period calendars (T=4..12)
    r3_x, r3_w, r3_y, r3_h = 48.0, 54.8, 40.6, 25.2
    cm.rounded_box(ax, r3_x, r3_y, r3_w, r3_h, fc=TINT_GREEN, ec=cm.C.green, lw=0.95, rad=1.8, zorder=2)
    cx2 = r3_x + r3_w / 2
    cm.annotate_neutral(ax, "NBB-DW + Temporal RLT-1", (cx2, 62.4), color=cm.C.ink, fontsize=7.3, fontweight="bold", zorder=4)
    _draw_nbb_calendar_glyph(ax, r3_x + 2.6, 51.0)
    cm.annotate_neutral(ax, r"$T\!=\!4$" + "–" + r"$12$, $\Gamma$ & rules", (r3_x + 36.4, 56.8), color=cm.C.slate, fontsize=6.6, zorder=4)
    cm.annotate_neutral(ax, r"86.1% fix ($p_{\mathrm{err}}\!\equiv\!0$)", (r3_x + 36.4, 51.8), color=cm.C.ink, fontsize=6.7, zorder=4)
    ax.plot([r3_x + 2.5, r3_x + r3_w - 2.5], [47.8, 47.8], color=cm.C.silver, lw=0.55, zorder=3)
    cm.annotate_neutral(ax, r"Global AL 0% at $T\!\geq\!8$ (window)", (cx2, 43.8), color=cm.C.ink, fontsize=6.5, zorder=4)

    cm.arrow(ax, r3_x + r3_w + 0.3, 43.8, 106.5, 43.8, color=cm.C.blue, lw=1.05, hl=3.2, hw=1.8, zorder=6)

    # Regime 2: Dense K=8 centered-rank router
    r2_x, r2_w, r2_y, r2_h = 48.0, 54.8, 12.2, 25.2
    cm.rounded_box(ax, r2_x, r2_y, r2_w, r2_h, fc=cm.C.white, ec=cm.C.slate, lw=0.80, rad=1.8, zorder=2)
    cm.annotate_neutral(ax, r"Dense $K\!=\!8$: $\mathrm{rank}_{\mathrm{cent}}(P)$ router", (cx2, 34.6), color=cm.C.ink, fontsize=7.1, fontweight="bold", zorder=4)

    sub_w, sub_y, sub_h = 25.2, 17.6, 14.0
    cm.rounded_box(ax, r2_x + 1.5, sub_y, sub_w, sub_h, fc=TINT_PURPLE, ec=cm.C.purple, lw=0.85, rad=1.2, zorder=3)
    c2l = r2_x + 1.5 + sub_w / 2
    cm.annotate_neutral(ax, "DW SDP+TRI / QCR", (c2l, 28.8), color=cm.C.ink, fontsize=6.8, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, r"$r < r^*$ (2.36 / 2.84)", (c2l, 24.0), color=cm.C.ink, fontsize=6.5, zorder=4)
    cm.annotate_neutral(ax, "Dual-valid bounds", (c2l, 19.7), color=cm.C.slate, fontsize=6.4, zorder=4)

    cm.rounded_box(ax, r2_x + r2_w - 1.5 - sub_w, sub_y, sub_w, sub_h, fc=TINT_BLUE, ec=cm.C.blue, lw=0.85, rad=1.2, zorder=3)
    c2r = r2_x + r2_w - 1.5 - sub_w / 2
    cm.annotate_neutral(ax, "Stair-1 Pairwise LP", (c2r, 28.8), color=cm.C.ink, fontsize=6.8, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, r"$r > r^*$ (high rank)", (c2r, 24.0), color=cm.C.ink, fontsize=6.5, zorder=4)
    cm.annotate_neutral(ax, r"$\mathrm{conv}(\Delta_K\!\times\!\Delta_K)$", (c2r, 19.7), color=cm.C.slate, fontsize=6.4, zorder=4)
    cm.annotate_neutral(ax, "CB invalid (non-additive)", (cx2, 14.5), color=cm.C.slate, fontsize=6.4, zorder=4)

    # Regime 4: Large M x T / bounded CT2D + Adaptive AL-Window
    r4_x, r4_w, r4_y, r4_h = 106.8, 51.8, 40.6, 25.2
    cm.rounded_box(ax, r4_x, r4_y, r4_w, r4_h, fc=TINT_BLUE, ec=cm.C.blue, lw=0.95, ls="--", rad=1.8, zorder=2)
    cx3 = r4_x + r4_w / 2
    cm.annotate_neutral(ax, "CT2D + Adaptive AL-Window", (cx3, 62.4), color=cm.C.ink, fontsize=7.2, fontweight="bold", zorder=4)
    _draw_ct2d_mini_glyph(ax, r4_x + 2.4, 50.4)
    cm.annotate_neutral(ax, r"Bounded $|\mathcal{W}_k|\!\leq\!30$, FO", (r4_x + 33.2, 56.8), color=cm.C.slate, fontsize=6.5, zorder=4)
    cm.annotate_neutral(ax, r"Exact $c^{\mathrm{eff}}$, $\mathrm{DR}_{q20}\!\leq\!20$", (r4_x + 33.2, 51.8), color=cm.C.ink, fontsize=6.6, zorder=4)
    ax.plot([r4_x + 2.5, r4_x + r4_w - 2.5], [47.8, 47.8], color=cm.C.silver, lw=0.55, zorder=3)
    cm.annotate_neutral(ax, "2–15 s FO; 60 s MILP crossover", (cx3, 43.8), color=cm.C.slate, fontsize=6.5, zorder=4)

    # Regime 5: Frustrated 0% persistence on unrestricted CPU
    r5_x, r5_w, r5_y, r5_h = 106.8, 51.8, 12.2, 25.2
    cm.rounded_box(ax, r5_x, r5_y, r5_w, r5_h, fc=cm.C.paper, ec=cm.C.ink, lw=0.95, rad=1.8, zorder=2)
    cm.annotate_neutral(ax, "Global Discrete SA / Tabu", (cx3, 34.4), color=cm.C.ink, fontsize=7.2, fontweight="bold", zorder=4)
    _draw_frustrated_clique_glyph(ax, r5_x + 8.0, 25.6)
    cm.annotate_neutral(ax, r"$\mathrm{fix}\!=\!0\%$ ($60\!\times\!8$, $\mathrm{MA}_{500}$)", (r5_x + 33.2, 28.6), color=cm.C.slate, fontsize=6.5, zorder=4)
    cm.annotate_neutral(ax, "0.43 s; CT trails 11.7–25.0%", (r5_x + 33.2, 23.6), color=cm.C.ink, fontsize=6.4, zorder=4)
    ax.plot([r5_x + 2.5, r5_x + r5_w - 2.5], [19.4, 19.4], color=cm.C.silver, lw=0.55, zorder=3)
    cm.annotate_neutral(ax, r"Unrestricted CPU ($\forall T$); no speedup claim", (cx3, 15.4), color=cm.C.slate, fontsize=6.4, zorder=4)

    return cm.save_pdf(fig, out_dir, "fig10_decision_map")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 10 (operating-regime decision map).")
    build_fig10(out_dir)


if __name__ == "__main__":
    main()
