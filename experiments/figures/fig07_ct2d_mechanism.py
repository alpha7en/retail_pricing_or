"""Figure 7: Context-preserving CT2D active window vs static cluster edge-drop (Sec. 6.1).

Generates 2 standalone vector PDFs in `experiments/figures/out/`:
  - `fig07a_ct2d_window.pdf`     (88.0 x 58.0 mm)
  - `fig07b_cluster_edgedrop.pdf` (68.0 x 58.0 mm)

Usage: python -I experiments/figures/fig07_ct2d_mechanism.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

TINT_BLUE = "#EBF4FA"
TINT_FROZEN = "#F4F4F4"


def build_fig07a(out_dir: Path) -> Path:
    cm.use(size=8.0)
    W, H = 88.0, 58.0
    fig, ax = cm.figure_canvas(width_mm=W, height_mm=H, xlim=(0.0, W), ylim=(0.0, H))

    gx0, gy0 = 11.2, 14.2
    n_rows, n_cols = 5, 5
    cw, ch = 6.5, 6.2
    gx1 = gx0 + n_cols * cw
    gy1 = gy0 + n_rows * ch

    win_c0, win_c1 = 1, 3
    win_r0, win_r1 = 1, 4
    wx0, wx1 = gx0 + win_c0 * cw, gx0 + win_c1 * cw
    wy0, wy1 = gy0 + win_r0 * ch, gy0 + win_r1 * ch

    for r in range(n_rows):
        for c in range(n_cols):
            cx = gx0 + c * cw
            cy = gy0 + r * ch
            in_win = (win_c0 <= c < win_c1) and (win_r0 <= r < win_r1)
            if in_win:
                rect = Rectangle((cx, cy), cw, ch, facecolor=TINT_BLUE, edgecolor="#B6D3E6", linewidth=0.50, zorder=2)
            else:
                rect = Rectangle((cx, cy), cw, ch, facecolor=TINT_FROZEN, edgecolor=cm.C.silver, linewidth=0.50, hatch="///", zorder=2)
            ax.add_patch(rect)

    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, facecolor="none", edgecolor=cm.C.slate, linewidth=0.75, zorder=3))
    ax.add_patch(
        Rectangle(
            (gx0 + 2 * cw + 0.45, wy0 + 0.45),
            2 * cw - 0.90,
            (wy1 - wy0) - 0.90,
            facecolor="none",
            edgecolor=cm.C.slate,
            linewidth=0.70,
            linestyle=(0, (3.0, 2.0)),
            zorder=4,
        )
    )
    ax.add_patch(Rectangle((wx0, wy0), wx1 - wx0, wy1 - wy0, facecolor="none", edgecolor=cm.C.blue, linewidth=1.35, zorder=5))

    x_mid = gx0 + 2 * cw
    for r in (1, 3):
        ym = gy0 + (r + 0.5) * ch
        ax.plot([x_mid - 1.9, x_mid + 1.9], [ym, ym], color=cm.C.amber, linewidth=1.35, solid_capstyle="round", zorder=6)
        ax.plot([x_mid - 1.9, x_mid + 1.9], [ym, ym], linestyle="none", marker="o", markersize=2.1, markerfacecolor=cm.C.amber, markeredgecolor=cm.C.amber, zorder=6)

    ym_mid = gy0 + 2.5 * ch
    ax.plot([wx0 - 2.3, wx0 + 0.9], [ym_mid, ym_mid], color=cm.C.amber, linewidth=1.25, solid_capstyle="round", zorder=6)
    ax.plot([wx1 - 0.9, wx1 + 2.3], [ym_mid, ym_mid], color=cm.C.amber, linewidth=1.25, solid_capstyle="round", zorder=6)

    for c in (1, 2):
        xm = gx0 + (c + 0.5) * cw
        cm.arrow(ax, xm, wy1 + 3.4, xm, wy1 + 0.15, color=cm.C.blue, lw=0.95, hl=2.9, hw=1.7, zorder=6)
        cm.arrow(ax, xm, wy0 - 3.4, xm, wy0 - 0.15, color=cm.C.blue, lw=0.95, hl=2.9, hw=1.7, zorder=6)
    for r in (1, 3):
        ym = gy0 + (r + 0.5) * ch
        cm.arrow(ax, wx0 - 3.3, ym, wx0 - 0.15, ym, color=cm.C.blue, lw=0.95, hl=2.9, hw=1.7, zorder=6)
    ym_r3 = gy0 + 3.5 * ch
    cm.arrow(ax, wx1 + 3.3, ym_r3, wx1 + 0.15, ym_r3, color=cm.C.blue, lw=0.95, hl=2.9, hw=1.7, zorder=6)

    cm.annotate_neutral(
        ax, r"$\mathcal{W}_k$", (0.5 * (wx0 + wx1), ym_mid),
        color=cm.C.ink, fontsize=7.4, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": TINT_BLUE, "edgecolor": "none", "alpha": 0.96},
        zorder=8,
    )
    cm.annotate_neutral(
        ax, r"$\mathcal{F}_k$", (gx0 + 4.5 * cw, gy0 + 4.5 * ch),
        color=cm.C.ink, fontsize=7.0, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": cm.C.white, "edgecolor": "none", "alpha": 0.94},
        zorder=8,
    )
    cm.annotate_neutral(
        ax, r"$\mathcal{W}_{k+1}$", (gx0 + 3.5 * cw, gy0 + 1.5 * ch),
        color=cm.C.slate, fontsize=6.4,
        bbox={"boxstyle": "round,pad=0.12", "facecolor": cm.C.white, "edgecolor": "none", "alpha": 0.92},
        zorder=8,
    )

    for c in range(n_cols):
        xm = gx0 + (c + 0.5) * cw
        cm.annotate_neutral(ax, rf"$t_{c + 1}$", (xm, gy1 + 2.0), color=cm.C.ink if (win_c0 <= c < win_c1) else cm.C.slate, fontsize=6.6)
    ax.plot([wx0 + 0.3, wx0 + 0.3, wx1 - 0.3, wx1 - 0.3], [gy1 + 4.1, gy1 + 5.0, gy1 + 5.0, gy1 + 4.1], color=cm.C.blue, linewidth=0.70, zorder=4)
    cm.annotate_neutral(ax, r"$w_T$", (0.5 * (wx0 + wx1), gy1 + 6.9), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, r"Week $t$", (gx0 + 4.0 * cw, gy1 + 6.9), color=cm.C.slate, fontsize=6.8)

    for r in range(n_rows):
        ym = gy0 + (r + 0.5) * ch
        cm.annotate_neutral(ax, str(n_rows - r), (gx0 - 1.5, ym), color=cm.C.ink if (win_r0 <= r < win_r1) else cm.C.slate, fontsize=6.4, ha="right")
    bx_m = gx0 - 4.7
    ax.plot([bx_m + 0.8, bx_m, bx_m, bx_m + 0.8], [wy0 + 0.3, wy0 + 0.3, wy1 - 0.3, wy1 - 0.3], color=cm.C.blue, linewidth=0.70, zorder=4)
    cm.annotate_neutral(ax, r"$w_M$", (bx_m - 2.2, 0.5 * (wy0 + wy1)), color=cm.C.ink, fontsize=6.8, rotation=90)
    cm.annotate_neutral(ax, r"SKU $i$", (1.6, gy1 + 2.0), color=cm.C.slate, fontsize=6.7, ha="left")

    bx, bw = 49.4, 37.4
    cm.arrow(ax, gx1 + 0.4, 36.8, bx - 0.4, 36.8, color=cm.C.blue, lw=1.05, hl=3.4, hw=2.0, zorder=6)
    cm.annotate_neutral(ax, r"$\bar{u}_{\mathcal{F}}$", (0.5 * (gx1 + bx), 40.0), color=cm.C.ink, fontsize=6.7)

    cm.rounded_box(ax, bx, 27.6, bw, 17.6, fc=cm.C.white, ec=cm.C.blue, lw=0.95, rad=1.6, zorder=3)
    cm.annotate_neutral(ax, "Exact boundary fold", (bx + bw / 2, 42.1), color=cm.C.ink, fontsize=7.2, fontweight="bold", zorder=4)
    ax.plot([bx + 2.5, bx + bw - 2.5], [39.3, 39.3], color=cm.C.faint, lw=0.7, zorder=4)
    cm.annotate_neutral(ax, r"$c^{\mathrm{eff}} = c_{\mathcal{W}} + Q_{\mathrm{sym},\mathcal{W}\mathcal{F}}\,\bar{u}_{\mathcal{F}}$", (bx + bw / 2, 35.5), color=cm.C.ink, fontsize=6.8, zorder=4)
    cm.annotate_neutral(ax, r"$b_{\mathrm{rem}} = \tilde{b} - A_{\mathcal{F}}\,\bar{u}_{\mathcal{F}}$", (bx + bw / 2, 30.5), color=cm.C.ink, fontsize=6.8, zorder=4)

    cm.arrow(ax, bx + bw / 2, 27.5, bx + bw / 2, 24.4, color=cm.C.ink, lw=0.80, hl=2.8, hw=1.6, zorder=6)

    cm.rounded_box(ax, bx, 14.2, bw, 9.9, fc=cm.C.paper, ec=cm.C.slate, lw=0.80, ls="--", rad=1.6, zorder=3)
    cm.annotate_neutral(ax, "Active DW subproblem", (bx + bw / 2, 21.3), color=cm.C.ink, fontsize=7.0, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, r"$A_{\mathcal{W}} u_{\mathcal{W}} \leq b_{\mathrm{rem}},\;|\mathcal{W}_k|\!\leq\!24$", (bx + bw / 2, 17.0), color=cm.C.slate, fontsize=6.5, zorder=4)

    y_k1, y_k2 = 8.4, 3.6
    ax.add_patch(Rectangle((11.2, y_k1 - 1.4), 3.6, 2.8, facecolor=TINT_FROZEN, edgecolor=cm.C.silver, linewidth=0.55, hatch="///", zorder=3))
    cm.annotate_neutral(ax, r"Frozen $\mathcal{F}_k$", (16.1, y_k1), color=cm.C.ink, fontsize=6.7, ha="left")

    ax.add_patch(Rectangle((49.4, y_k1 - 1.4), 3.6, 2.8, facecolor=TINT_BLUE, edgecolor=cm.C.blue, linewidth=1.0, zorder=3))
    cm.annotate_neutral(ax, r"Active $\mathcal{W}_k$", (54.3, y_k1), color=cm.C.ink, fontsize=6.7, ha="left")

    ax.plot([11.2, 14.8], [y_k2, y_k2], color=cm.C.amber, linewidth=1.35, solid_capstyle="round", zorder=3)
    ax.plot([11.2, 14.8], [y_k2, y_k2], linestyle="none", marker="o", markersize=2.0, markerfacecolor=cm.C.amber, markeredgecolor=cm.C.amber, zorder=4)
    cm.annotate_neutral(ax, r"Menu $\lambda_{\mathrm{menu}}$", (16.1, y_k2), color=cm.C.ink, fontsize=6.7, ha="left")

    cm.arrow(ax, 49.4, y_k2, 53.2, y_k2, color=cm.C.blue, lw=0.95, hl=2.8, hw=1.6, zorder=6)
    cm.annotate_neutral(ax, "Boundary fold", (54.3, y_k2), color=cm.C.ink, fontsize=6.7, ha="left")

    return cm.save_pdf(fig, out_dir, "fig07a_ct2d_window")


def build_fig07b(out_dir: Path) -> Path:
    cm.use(size=8.0)
    W, H = 68.0, 58.0
    fig, ax = cm.figure_canvas(width_mm=W, height_mm=H, xlim=(0.0, W), ylim=(0.0, H))

    y_bot, y_top = 14.2, 45.2
    hull_h = y_top - y_bot
    c1_x, c1_w = 2.6, 22.0
    c2_x, c2_w = 43.4, 22.0
    cm.rounded_box(ax, c1_x, y_bot, c1_w, hull_h, fc=cm.C.paper, ec=cm.C.slate, lw=0.90, rad=2.4, zorder=2)
    cm.rounded_box(ax, c2_x, y_bot, c2_w, hull_h, fc=cm.C.paper, ec=cm.C.slate, lw=0.90, rad=2.4, zorder=2)

    cm.annotate_neutral(ax, r"Cluster $C_1$", (c1_x + c1_w / 2, y_top - 3.3), color=cm.C.ink, fontsize=7.3, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, r"Cluster $C_2$", (c2_x + c2_w / 2, y_top - 3.3), color=cm.C.ink, fontsize=7.3, fontweight="bold", zorder=4)

    pts1 = [(8.0, 34.8), (19.6, 34.8), (19.6, 20.4), (8.0, 20.4)]
    pts2 = [(48.4, 34.8), (60.0, 34.8), (60.0, 20.4), (48.4, 20.4)]

    for pts in (pts1, pts2):
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=cm.C.ink, linewidth=0.90, zorder=4)
        ax.plot([pts[0][0], pts[2][0]], [pts[0][1], pts[2][1]], color=cm.C.slate, linewidth=0.75, linestyle="--", zorder=4)

    cut_x = 34.0
    ax.plot([cut_x, cut_x], [y_bot - 1.0, y_top + 2.2], color=cm.C.vermilion, linewidth=0.85, linestyle=":", zorder=3)

    severed_pairs = [(pts1[1], pts2[0]), (pts1[1], pts2[3]), (pts1[2], pts2[3])]
    for p, q in severed_pairs:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=cm.C.vermilion, linewidth=1.15, linestyle=(0, (3.2, 2.2)), zorder=4)
        t = (cut_x - p[0]) / (q[0] - p[0])
        cy = p[1] + t * (q[1] - p[1])
        ax.plot([cut_x], [cy], marker="o", markersize=6.0, markerfacecolor=cm.C.white, markeredgecolor="none", zorder=5)
        d = 1.65
        ax.plot([cut_x - d, cut_x + d], [cy - d, cy + d], color=cm.C.vermilion, linewidth=1.35, zorder=6)
        ax.plot([cut_x - d, cut_x + d], [cy + d, cy - d], color=cm.C.vermilion, linewidth=1.35, zorder=6)

    for pts in (pts1, pts2):
        for px, py in pts:
            ax.plot([px], [py], marker="o", markersize=4.6, markerfacecolor=cm.C.white, markeredgecolor=cm.C.ink, markeredgewidth=0.90, zorder=7)

    cm.annotate_neutral(ax, r"Cut: $Q_{ij} \!\to\! 0$", (cut_x, y_top + 4.8), color=cm.C.ink, fontsize=7.0, fontweight="bold")

    y_k1, y_k2 = 8.4, 3.6
    ax.plot([2.8, 7.2], [y_k1, y_k1], color=cm.C.ink, linewidth=0.95, zorder=3)
    cm.annotate_neutral(ax, r"Intra $Q_{ij}\!<\!0$", (8.6, y_k1), color=cm.C.ink, fontsize=6.6, ha="left")

    ax.plot([34.4, 39.8], [y_k1, y_k1], color=cm.C.vermilion, linewidth=1.15, linestyle=(0, (3.0, 2.0)), zorder=3)
    d = 1.05
    ax.plot([37.1 - d, 37.1 + d], [y_k1 - d, y_k1 + d], color=cm.C.vermilion, linewidth=1.2, zorder=4)
    ax.plot([37.1 - d, 37.1 + d], [y_k1 + d, y_k1 - d], color=cm.C.vermilion, linewidth=1.2, zorder=4)
    cm.annotate_neutral(ax, r"Dropped $Q_{ij}\!\to\!0$", (41.2, y_k1), color=cm.C.ink, fontsize=6.6, ha="left")

    ax.plot([2.8, 7.2], [y_k2, y_k2], color=cm.C.slate, linewidth=0.80, linestyle="--", zorder=3)
    cm.annotate_neutral(ax, r"Intra $Q_{ij}\!>\!0$", (8.6, y_k2), color=cm.C.ink, fontsize=6.6, ha="left")

    ax.plot([36.0, 38.2], [y_k2 - 1.1, y_k2 + 1.1], color=cm.C.slate, linewidth=0.95, zorder=3)
    ax.plot([37.1], [y_k2], marker="o", markersize=4.6, markerfacecolor="none", markeredgecolor=cm.C.slate, markeredgewidth=0.85, zorder=3)
    cm.annotate_neutral(ax, r"No $c^{\mathrm{eff}},\,b_{\mathrm{rem}}$", (41.2, y_k2), color=cm.C.slate, fontsize=6.6, ha="left")

    return cm.save_pdf(fig, out_dir, "fig07b_cluster_edgedrop")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 7 (CT2D active window vs static cluster edge-drop).")
    build_fig07a(out_dir)
    build_fig07b(out_dir)


if __name__ == "__main__":
    main()
