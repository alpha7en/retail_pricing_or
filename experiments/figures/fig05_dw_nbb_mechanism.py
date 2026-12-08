"""Figure 5: Domain-Wall weighted-L1 menu-cost submodularity and NBB-DW linearization (Sec. 5).

Generates `fig05_dw_nbb_mechanism.pdf` (155.0 x 58.0 mm) in `experiments/figures/out/`.
Usage: python -I experiments/figures/fig05_dw_nbb_mechanism.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

TINT_BLUE = "#F3F8FC"
TINT_GREEN = "#F4FAF7"
TINT_VERM = "#FDF6F2"


def _v_bracket(ax, x: float, y0: float, y1: float, tick_w: float = 1.4, color: str = cm.C.slate, lw: float = 0.65) -> None:
    ax.plot([x - tick_w, x, x, x - tick_w], [y0 + 0.5, y0 + 0.5, y1 - 0.5, y1 - 0.5], color=color, linewidth=lw, zorder=3)


def build_fig05(out_dir: Path) -> Path:
    cm.use(size=8.0)
    W_FIG, H_FIG = cm.W_WIDE, 58.0
    fig, ax = cm.figure_canvas(width_mm=W_FIG, height_mm=H_FIG, xlim=(0.0, W_FIG), ylim=(0.0, H_FIG))

    # Stage 1: Irregular K=4 price ladder
    cm.annotate_neutral(ax, r"Irregular $K\!=\!4$ ladder", (15.1, 55.2), color=cm.C.ink, fontsize=7.4, fontweight="bold")
    cm.rounded_box(ax, 1.0, 2.5, 28.2, 49.5, fc=cm.C.paper, ec=cm.C.silver, lw=0.65, rad=1.6, zorder=1)

    ax_x = 10.6
    p_ys = [47.2, 39.2, 23.0, 13.4]
    p_labels = [r"$p_0$", r"$p_1$", r"$p_2$", r"$p_3$"]

    ax.plot([ax_x, ax_x], [p_ys[-1], p_ys[0]], color=cm.C.ink, linewidth=1.05, zorder=3)
    for py, plbl in zip(p_ys, p_labels):
        ax.plot([ax_x - 1.3, ax_x + 1.3], [py, py], color=cm.C.ink, linewidth=0.85, zorder=4)
        ax.add_patch(Circle((ax_x, py), radius=1.15, facecolor=cm.C.white, edgecolor=cm.C.ink, linewidth=0.85, zorder=5))
        cm.annotate_neutral(ax, plbl, (ax_x - 2.5, py), color=cm.C.ink, fontsize=7.2, ha="right")

    delta_labels = [r"$\Delta^p_{i,1}$", r"$\Delta^p_{i,2}$", r"$\Delta^p_{i,3}$"]
    for idx in range(3):
        y_hi, y_lo = p_ys[idx], p_ys[idx + 1]
        _v_bracket(ax, ax_x + 4.2, y_lo, y_hi, tick_w=1.5, color=cm.C.slate, lw=0.65)
        cm.annotate_neutral(ax, delta_labels[idx], (ax_x + 5.7, 0.5 * (y_hi + y_lo)), color=cm.C.ink, fontsize=7.0, ha="left")

    cm.annotate_neutral(ax, r"$p_0 > p_1 > p_2 > p_3$", (15.1, 8.6), color=cm.C.slate, fontsize=6.7)
    cm.annotate_neutral(ax, r"$u_{i,t,r} = \mathbf{1}[k_{i,t} \geq r]$", (15.1, 4.7), color=cm.C.ink, fontsize=6.7)

    cm.arrow(ax, 29.8, 30.8, 40.0, 30.8, color=cm.C.ink, lw=0.85)
    cm.annotate_neutral(ax, "DW map", (34.9, 34.4), color=cm.C.slate, fontsize=6.6)

    # Stage 2: Monotone DW chains and K-1 submodular edges (Theorem 3)
    x2, w2 = 40.6, 57.0
    cm.annotate_neutral(ax, "Monotone DW chains (Thm. 3)", (x2 + w2 / 2, 55.2), color=cm.C.ink, fontsize=7.4, fontweight="bold")
    cm.rounded_box(ax, x2, 2.5, w2, 49.5, fc=TINT_BLUE, ec=cm.C.blue, lw=0.90, rad=1.6, zorder=1)

    xc_l, xc_r = 51.1, 87.1
    nw, nh = 15.0, 5.8
    ys_r = [41.6, 30.8, 20.0]

    cm.annotate_neutral(ax, r"Week $t-1$", (xc_l, 48.8), color=cm.C.ink, fontsize=7.1, fontweight="bold")
    cm.annotate_neutral(ax, r"Week $t$", (xc_r, 48.8), color=cm.C.ink, fontsize=7.1, fontweight="bold")

    for xc in (xc_l, xc_r):
        for k in range(2):
            y_top_n = ys_r[k] - nh / 2
            y_bot_n = ys_r[k + 1] + nh / 2
            ax.plot([xc, xc], [y_bot_n, y_top_n], color=cm.C.slate, linewidth=0.80, zorder=2)
            cm.annotate_neutral(ax, r"$\geq$", (xc, 0.5 * (y_top_n + y_bot_n)), color=cm.C.ink, fontsize=7.0, halo=True, zorder=4)

    edge_lws = [1.30, 1.95, 1.40]
    for r_idx, (yr, elw) in enumerate(zip(ys_r, edge_lws), start=1):
        cm.rounded_box(ax, xc_l - nw / 2, yr - nh / 2, nw, nh, fc=cm.C.white, ec=cm.C.ink, lw=0.80, rad=1.1, zorder=4)
        cm.rounded_box(ax, xc_r - nw / 2, yr - nh / 2, nw, nh, fc=cm.C.white, ec=cm.C.ink, lw=0.80, rad=1.1, zorder=4)
        cm.annotate_neutral(ax, rf"$u_{{i,t-1,\!{r_idx}}}$", (xc_l, yr), color=cm.C.ink, fontsize=6.9, zorder=5)
        cm.annotate_neutral(ax, rf"$u_{{i,t,\!{r_idx}}}$", (xc_r, yr), color=cm.C.ink, fontsize=6.9, zorder=5)

        ax.plot([xc_l + nw / 2, xc_r - nw / 2], [yr, yr], color=cm.C.blue, linewidth=elw, linestyle="-", zorder=3)
        cm.annotate_neutral(
            ax,
            rf"$-2\lambda_{{\mathrm{{menu}}}}\Delta^p_{{i,{r_idx}}}$",
            (0.5 * (xc_l + xc_r), yr + 2.7),
            color=cm.C.ink,
            fontsize=6.7,
            zorder=5,
        )

    ax.plot([x2 + 3.0, x2 + w2 - 3.0], [14.2, 14.2], color=cm.C.silver, linewidth=0.55, zorder=2)
    cm.annotate_neutral(ax, r"$|p_{i,a}\!-\!p_{i,b}| = \Sigma_{r}\,\Delta^p_{i,r}(u_r(a)\!-\!u_r(b))^2$", (x2 + w2 / 2, 10.2), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, r"$K\!-\!1$ sparse submodular edges ($\leq 0$)", (x2 + w2 / 2, 5.2), color=cm.C.slate, fontsize=6.7)

    cm.arrow(ax, 98.1, 30.8, 105.0, 30.8, color=cm.C.ink, lw=0.85)
    cm.annotate_neutral(ax, "NBB", (101.55, 34.4), color=cm.C.ink, fontsize=6.7, fontweight="bold")

    # Stage 3: LP phantom trap vs exact NBB-DW linearization (Proposition 2)
    x3, w3 = 105.6, 48.4
    xm3 = x3 + w3 / 2
    cm.annotate_neutral(ax, "NBB-DW linearization (Prop. 2)", (xm3, 55.2), color=cm.C.ink, fontsize=7.4, fontweight="bold")

    cm.rounded_box(ax, x3, 30.0, w3, 22.0, fc=TINT_VERM, ec=cm.C.vermilion, lw=0.90, ls="--", rad=1.5, zorder=1)
    cm.annotate_neutral(ax, "LP phantom under NBB", (xm3, 49.1), color=cm.C.ink, fontsize=7.0, fontweight="bold")

    px_l, px_r, py_top = x3 + 11.8, x3 + w3 - 11.8, 40.6
    ax.plot([px_l + 3.0, px_r - 3.0], [py_top, py_top], color=cm.C.vermilion, linewidth=1.25, linestyle="--", zorder=3)
    for px in (px_l, px_r):
        ax.add_patch(Circle((px, py_top), radius=3.0, facecolor=cm.C.white, edgecolor=cm.C.vermilion, linewidth=0.95, zorder=4))
        cm.annotate_neutral(ax, "0.5", (px, py_top), color=cm.C.ink, fontsize=7.0, zorder=5)

    cm.annotate_neutral(ax, r"$\bar{u}\!=\!0.5,\; y\!=\!0.5$", (xm3, py_top + 3.2), color=cm.C.ink, fontsize=6.7)
    cm.annotate_neutral(ax, r"Relaxed cost $= 0$ (gap $\propto \lambda_{\mathrm{menu}}$)", (xm3, 33.0), color=cm.C.ink, fontsize=6.7)

    cm.arrow(ax, xm3, 29.7, xm3, 25.0, color=cm.C.green, lw=1.05, hl=3.2, hw=1.9, zorder=5)
    cm.annotate_neutral(ax, r"$u_{i,t-1,\!1} u_{i,t,\!1} = 0$", (xm3 + 1.8, 27.4), color=cm.C.ink, fontsize=6.6, ha="left")

    cm.rounded_box(ax, x3, 2.5, w3, 22.0, fc=TINT_GREEN, ec=cm.C.green, lw=0.95, ls="-", rad=1.5, zorder=1)
    cm.annotate_neutral(ax, r"Exact NBB-DW (cross-term $\equiv 0$)", (xm3, 21.6), color=cm.C.ink, fontsize=6.9, fontweight="bold")

    py_bot = 13.8
    ax.plot([px_l + 6.9, px_r - 6.9], [py_bot, py_bot], color=cm.C.silver, linewidth=0.90, linestyle=":", zorder=2)
    ax.plot([xm3 - 0.8, xm3 - 0.1], [py_bot - 1.7, py_bot + 1.7], color=cm.C.green, linewidth=1.15, zorder=4)
    ax.plot([xm3 + 0.1, xm3 + 0.8], [py_bot - 1.7, py_bot + 1.7], color=cm.C.green, linewidth=1.15, zorder=4)

    for px, lbl in ((px_l, r"Week $t\!-\!1$"), (px_r, r"Week $t$")):
        cm.rounded_box(ax, px - 6.8, py_bot - 2.6, 13.6, 5.2, fc=cm.C.white, ec=cm.C.green, lw=0.85, rad=1.0, zorder=4)
        cm.annotate_neutral(ax, lbl, (px, py_bot), color=cm.C.ink, fontsize=6.6, zorder=5)

    cm.annotate_neutral(ax, r"$\Sigma_{r}\,\Delta^p_{i,r}(u_{i,t,r} + u_{i,t-1,r})$  ($p_{\mathrm{err}}\!\equiv\!0$)", (xm3, 6.0), color=cm.C.ink, fontsize=6.8)

    return cm.save_pdf(fig, out_dir, "fig05_dw_nbb_mechanism")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 5 (Domain-Wall menu-cost & NBB-DW mechanism).")
    build_fig05(out_dir)


if __name__ == "__main__":
    main()
