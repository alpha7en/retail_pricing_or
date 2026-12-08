"""Figure 3: Signed-graph frustration, guarded probing, and pure-halo RLT-1 closure (Sec. 3.4).

Generates 2 standalone vector PDFs (80.0 x 58.0 mm) in `experiments/figures/out/`:
  - `fig03a_signed_frustration.pdf` (4-SKU signed graph + guarded floor-capacity cut, Thm. 1)
  - `fig03b_pure_halo_rlt1.pdf`     (Pure-halo duality gap & persistence closure, Thm. 2)

Usage: python -I experiments/figures/fig03_signed_mechanisms.py [--out-dir DIR]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SRC_LAGRANGIAN = "persistence_audit/lagrangian_qpbo.json"
PANEL_W = cm.W_SUB2
PANEL_H = cm.H_SUB2
TINT_BLUE = "#F3F8FC"
TINT_AMBER = "#FDF6E7"


def _circle_node(
    ax,
    x: float,
    y: float,
    r: float,
    label: str,
    fc: str = cm.C.white,
    ec: str = cm.C.ink,
    lw: float = 0.85,
    fontsize: float = 6.9,
    fontweight: str = "normal",
    zorder: int = 5,
) -> None:
    ax.add_patch(Circle((x, y), radius=r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))
    cm.annotate_neutral(ax, label, (x, y), color=cm.C.ink, fontsize=fontsize, fontweight=fontweight, zorder=zorder + 1)


def _edge_arrow_trimmed(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    r0: float,
    r1: float,
    color: str = cm.C.slate,
    lw: float = 0.72,
    ls: str = "-",
    zorder: int = 3,
) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    ux, uy = dx / dist, dy / dist
    cm.arrow(
        ax,
        p0[0] + ux * (r0 + 0.25),
        p0[1] + uy * (r0 + 0.25),
        p1[0] - ux * (r1 + 0.30),
        p1[1] - uy * (r1 + 0.30),
        color=color,
        lw=lw,
        ls=ls,
        hl=2.5,
        hw=1.45,
        zorder=zorder,
    )


def build_fig03a(out_dir: Path) -> Path:
    cm.use(size=8.0)
    W, H = PANEL_W, PANEL_H
    fig, ax = cm.figure_canvas(width_mm=W, height_mm=H, xlim=(0.0, W), ylim=(0.0, H))

    cm.annotate_neutral(ax, "Signed 4-SKU graph", (15.5, 55.2), color=cm.C.ink, fontsize=7.2, fontweight="bold")
    pts = {1: (6.8, 44.5), 2: (24.4, 44.5), 3: (24.4, 24.0), 4: (6.8, 24.0)}

    ax.add_patch(Polygon([pts[1], pts[2], pts[3]], closed=True, facecolor=TINT_AMBER, edgecolor="none", zorder=1))
    cm.annotate_neutral(ax, "frustrated", (18.6, 38.6), color=cm.C.slate, fontsize=6.4, zorder=2)

    for u, v in ((1, 2), (1, 4), (4, 3)):
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=cm.C.ink, linewidth=1.25, linestyle="-", zorder=3)
    for u, v in ((2, 3), (1, 3)):
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=cm.C.amber, linewidth=1.45, linestyle="--", zorder=3)

    cm.annotate_neutral(ax, r"$-$", (15.6, 47.0), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, r"$-$", (3.8, 34.3), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, r"$-$", (15.6, 21.2), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, r"$+$", (27.3, 34.3), color=cm.C.ink, fontsize=6.8)
    cm.annotate_neutral(ax, r"$+$", (13.9, 34.2), color=cm.C.ink, fontsize=6.8, halo=True)

    for idx, (px, py) in pts.items():
        _circle_node(ax, px, py, r=2.55, label=str(idx), fc=cm.C.white, ec=cm.C.ink, lw=0.90, fontsize=7.0, fontweight="bold", zorder=5)

    ax.plot([2.5, 8.0], [12.0, 12.0], color=cm.C.ink, linewidth=1.25, linestyle="-", zorder=3)
    cm.annotate_neutral(ax, r"$Q_{ij} < 0$ cannib.", (9.2, 12.0), color=cm.C.ink, fontsize=6.7, ha="left")
    ax.plot([2.5, 8.0], [6.4, 6.4], color=cm.C.amber, linewidth=1.45, linestyle="--", zorder=3)
    cm.annotate_neutral(ax, r"$Q_{ij} > 0$ halo", (9.2, 6.4), color=cm.C.ink, fontsize=6.7, ha="left")

    cm.arrow(ax, 29.2, 38.6, 35.8, 38.6, color=cm.C.ink, lw=0.85, hl=3.0, hw=1.7)
    cm.annotate_neutral(ax, r"$G(\lambda,\sigma)$", (32.5, 42.1), color=cm.C.slate, fontsize=6.5)

    cm.annotate_neutral(ax, "Guarded floor-capacity cut", (57.7, 55.2), color=cm.C.ink, fontsize=7.2, fontweight="bold")
    cm.rounded_box(ax, 36.4, 26.2, 42.6, 26.0, fc=cm.C.white, ec=cm.C.silver, lw=0.65, rad=1.5, zorder=1)

    net = {
        "s": (40.8, 38.8),
        "xi": (51.6, 44.6),
        "xib": (51.6, 33.0),
        "xj": (63.8, 44.6),
        "xjb": (63.8, 33.0),
        "t": (74.6, 38.8),
    }
    r_net = 2.45
    for u, v in (("s", "xi"), ("s", "xib"), ("xi", "xj"), ("xib", "xjb"), ("xj", "t"), ("xjb", "t")):
        _edge_arrow_trimmed(ax, net[u], net[v], r_net, r_net, color=cm.C.slate, lw=0.72, zorder=3)
    _edge_arrow_trimmed(ax, net["xi"], net["xjb"], r_net, r_net, color=cm.C.amber, lw=0.85, ls="--", zorder=3)

    _circle_node(ax, *net["s"], r=r_net, label=r"$s$", fc=TINT_BLUE, ec=cm.C.blue, lw=0.95, fontsize=7.0)
    _circle_node(ax, *net["xi"], r=r_net, label=r"$x_i$", fc=cm.C.white, ec=cm.C.ink, lw=0.80, fontsize=6.9)
    _circle_node(ax, *net["xib"], r=r_net, label=r"$\bar{x}_i$", fc=cm.C.white, ec=cm.C.ink, lw=0.80, fontsize=6.9)
    _circle_node(ax, *net["xj"], r=r_net, label=r"$x_j$", fc=cm.C.white, ec=cm.C.ink, lw=0.80, fontsize=6.9)
    _circle_node(ax, *net["xjb"], r=r_net, label=r"$\bar{x}_j$", fc=cm.C.white, ec=cm.C.ink, lw=0.80, fontsize=6.9)
    _circle_node(ax, *net["t"], r=r_net, label=r"$t$", fc=cm.C.paper, ec=cm.C.ink, lw=0.95, fontsize=7.0)

    cut_y = np.linspace(30.6, 47.4, 24)
    cut_x = 57.7 + 1.0 * np.sin((cut_y - 38.8) * 0.28)
    ax.plot(cut_x, cut_y, color=cm.C.blue, linewidth=1.35, linestyle="--", zorder=6)

    cm.annotate_neutral(ax, r"$\lfloor S_{\mathrm{cap}} c_{uv} \rfloor$", (57.7, 49.7), color=cm.C.ink, fontsize=6.9, halo=True, zorder=7)
    cm.annotate_neutral(ax, r"Certified min-cut $\underline{L} \leq L_{\mathrm{QPBO}}$", (57.7, 27.9), color=cm.C.slate, fontsize=6.5, zorder=7)

    cm.arrow(ax, 57.7, 26.0, 57.7, 22.3, color=cm.C.blue, lw=0.95, hl=3.0, hw=1.8, zorder=5)

    cm.rounded_box(ax, 36.4, 2.2, 42.6, 19.6, fc=TINT_BLUE, ec=cm.C.blue, lw=0.95, rad=1.6, zorder=2)
    cm.annotate_neutral(ax, r"Strict branch probe ($x_i = b_0$)", (57.7, 18.8), color=cm.C.ink, fontsize=6.9, fontweight="bold", zorder=4)
    cm.annotate_neutral(ax, r"$\underline{L}^{(S_{\mathrm{cap}})} > E_{\mathrm{UB}} + \varepsilon_{\mathrm{fp}}$", (57.7, 12.1), color=cm.C.ink, fontsize=8.6, zorder=4)
    cm.annotate_neutral(ax, r"$\Rightarrow\; x_i^* = 1 - b_0\quad (p_{\mathrm{err}} \equiv 0)$", (57.7, 5.8), color=cm.C.ink, fontsize=7.0, fontweight="bold", zorder=4)

    return cm.save_pdf(fig, out_dir, "fig03a_signed_frustration")


def build_fig03b(out_dir: Path) -> Path:
    cm.use(size=8.0)
    d01 = cm.load_json(SRC_LAGRANGIAN)["exp2_theorem2_pure_halo_paradox"]
    m5_tbl = d01["heterogeneous_m5_table"]
    sym_tbl = d01["symmetric_exact_table"]

    for row in sym_tbl:
        assert int(row["n"]) == 12
        assert abs(float(row["tri_lp_gap"]) - float(row["G_lag_exact"])) < 1e-9
        assert abs(float(row["rlt1_lp_gap"])) < 1e-9
        assert int(row["max_nogo_single_lam_fixed"]) == 0
    k12_nogo_fix_pct = float(max(int(r["max_nogo_single_lam_fixed"]) for r in sym_tbl))

    p_halo = np.array([float(r["p_halo"]) for r in m5_tbl], dtype=float)
    lag_gap = np.array([float(r["lag_gap_pct_mean"]) for r in m5_tbl], dtype=float)
    tri_gap = np.array([float(r["tri_gap_pct_mean"]) for r in m5_tbl], dtype=float)
    rlt_gap = np.array([float(r["rlt1_gap_pct_mean"]) for r in m5_tbl], dtype=float)

    lag_fix = np.array([float(r["con_lag_fix_mean"]) * 100.0 for r in m5_tbl], dtype=float)
    tri_fix = np.array([float(r["tri_fix_mean"]) * 100.0 for r in m5_tbl], dtype=float)
    rlt_fix = np.array([float(r["rlt1_fix_mean"]) * 100.0 for r in m5_tbl], dtype=float)

    for r in m5_tbl:
        assert int(r["total_errors"]) == 0
    assert abs(lag_gap[-1] - 9.178468539971337) < 1e-6
    assert abs(rlt_gap[-1] - 0.3226524641892282) < 1e-6
    assert abs(lag_fix[-1] - 24.285714285714288) < 1e-6
    assert abs(rlt_fix[-1] - 94.28571428571428) < 1e-6

    fig = plt.figure(figsize=(PANEL_W * cm.MM, PANEL_H * cm.MM), layout="constrained")
    gs = GridSpec(1, 2, figure=fig, wspace=0.10)
    ax_gap = fig.add_subplot(gs[0, 0])
    ax_fix = fig.add_subplot(gs[0, 1])
    cm.clean_ax(ax_gap)
    cm.clean_ax(ax_fix)

    specs = [
        ("Lag. QPBO-P", lag_gap, lag_fix, cm.C.vermilion, "-.", "D", cm.C.vermilion, 3.6),
        ("QPBO+Tri", tri_gap, tri_fix, cm.C.purple, "--", "s", cm.C.white, 3.8),
        ("RLT-1", rlt_gap, rlt_fix, cm.C.blue, "-", "^", cm.C.blue, 4.0),
    ]

    for ax in (ax_gap, ax_fix):
        ax.axvspan(0.88, 1.08, color=cm.C.paper, linewidth=0.0, zorder=0)

    for lbl, yg, yf, col, ls, mk, mfc, ms in specs:
        ax_gap.plot(p_halo, yg, color=col, linestyle=ls, linewidth=1.30, marker=mk, markersize=ms, markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=0.90, label=lbl, zorder=4)
        ax_fix.plot(p_halo, yf, color=col, linestyle=ls, linewidth=1.30, marker=mk, markersize=ms, markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=0.90, zorder=4)

    ax_fix.axhline(k12_nogo_fix_pct, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)
    ax_fix.plot([1.0], [k12_nogo_fix_pct], marker="o", markersize=3.4, markerfacecolor=cm.C.white, markeredgecolor=cm.C.ink, markeredgewidth=0.85, zorder=5)
    cm.annotate_neutral(ax_fix, r"$K_{12}$ no-go: 0%", (0.48, 4.5), color=cm.C.slate, fontsize=6.4, ha="center", va="bottom")

    cm.annotate_neutral(ax_gap, f"{lag_gap[-1]:.2f}%", (1.0, lag_gap[-1]), xytext=(3, 5.5), color=cm.C.ink, fontsize=6.7, ha="right", va="bottom")
    cm.annotate_neutral(ax_gap, f"{tri_gap[-1]:.2f}%", (1.0, tri_gap[-1]), xytext=(3, 5.5), color=cm.C.ink, fontsize=6.6, ha="right", va="bottom")
    cm.annotate_neutral(ax_gap, f"{rlt_gap[-1]:.2f}%", (1.0, rlt_gap[-1]), xytext=(3, 5.0), color=cm.C.ink, fontsize=6.7, ha="right", va="bottom")

    ratio = lag_gap[-1] / rlt_gap[-1]
    bx_brk = 1.08
    ax_gap.plot([bx_brk - 0.032, bx_brk, bx_brk, bx_brk - 0.032], [rlt_gap[-1], rlt_gap[-1], lag_gap[-1], lag_gap[-1]], color=cm.C.slate, linewidth=0.72, zorder=5)
    cm.annotate_neutral(ax_gap, f"{ratio:.1f}×", (bx_brk - 0.028, 5.55), color=cm.C.slate, fontsize=6.6, ha="right", va="center")

    cm.annotate_neutral(ax_fix, f"{rlt_fix[-1]:.1f}%", (1.0, rlt_fix[-1]), xytext=(3, 6.0), color=cm.C.ink, fontsize=6.7, ha="right", va="bottom")
    cm.annotate_neutral(ax_fix, f"{tri_fix[-1]:.1f}%", (1.0, tri_fix[-1]), xytext=(2, -7.5), color=cm.C.ink, fontsize=6.6, ha="right", va="top")
    cm.annotate_neutral(ax_fix, f"{lag_fix[-1]:.1f}%", (1.0, lag_fix[-1]), xytext=(2, -7.5), color=cm.C.ink, fontsize=6.7, ha="right", va="top")

    ax_gap.set_xlim(-0.08, 1.14)
    ax_gap.set_ylim(-0.6, 11.4)
    ax_gap.set_xticks([0.0, 0.5, 1.0])
    ax_gap.set_xticklabels(["0", "0.5", "1"])
    ax_gap.set_yticks([0, 3, 6, 9])
    ax_gap.set_ylabel("Dual gap (%)")

    ax_fix.set_xlim(-0.08, 1.12)
    ax_fix.set_ylim(-6.0, 115.0)
    ax_fix.set_xticks([0.0, 0.5, 1.0])
    ax_fix.set_xticklabels(["0", "0.5", "1"])
    ax_fix.set_yticks([0, 25, 50, 75, 100])
    ax_fix.set_ylabel("Fixed vars (%)")

    fig.supxlabel(r"Halo share $p_{\mathrm{halo}}$", fontsize=8.0, color=cm.C.ink)

    handles = [
        Line2D([0], [0], color=col, linestyle=ls, linewidth=1.25, marker=mk, markersize=ms, markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=0.85, label=lbl)
        for lbl, _, _, col, ls, mk, mfc, ms in specs
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, columnspacing=0.8, handlelength=1.4, handletextpad=0.35, fontsize=6.8, frameon=False)

    return cm.save_pdf(fig, out_dir, "fig03b_pure_halo_rlt1")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 3 (signed frustration & pure-halo RLT-1 closure).")
    build_fig03a(out_dir)
    build_fig03b(out_dir)


if __name__ == "__main__":
    main()
