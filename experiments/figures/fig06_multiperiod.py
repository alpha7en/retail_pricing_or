"""Figure 6: Multi-period NBB-DW persistence and sparse Temporal RLT-1 phase diagram (Sec. 5).

Generates 2 standalone vector PDFs (80.0 x 62.0 mm) in `experiments/figures/out/`:
  - `fig06a_nbb_dw_dumbbell.pdf`     (NBB-DW vs Ferro QPBO-P across Dominick's & 5 POS panels)
  - `fig06b_temporal_rlt1_phase.pdf` (Sparse Temporal RLT-1 2D (lambda_menu, eta) phase map)

Usage: python -I experiments/figures/fig06_multiperiod.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SRC_NBB = "multiperiod_rlt1/nbb_and_rlt1_summary.json"
SRC_RANK = "polyhedral_crossover/rank_crossover_and_rlt1.json"
SRC_SPATIO = "windowed_tournament/spatiotemporal_and_external.json"

PANEL_W = cm.W_SUB2
PANEL_H = cm.H_ROW2


def _draw_left_group_bracket(
    ax_grp,
    y_bot: float,
    y_top: float,
    label: str,
    x_spine: float = 0.80,
    tick_w: float = 0.18,
    x_text: float = 0.44,
    fontsize: float = 6.6,
) -> None:
    ax_grp.plot([x_spine + tick_w, x_spine, x_spine, x_spine + tick_w], [y_bot, y_bot, y_top, y_top], color=cm.C.slate, linewidth=0.65, solid_capstyle="butt", zorder=2)
    cm.annotate_neutral(ax_grp, label, (x_text, 0.5 * (y_bot + y_top)), color=cm.C.slate, fontsize=fontsize, ha="center", va="center", rotation=90, linespacing=1.12)


def build_fig06a(out_dir: Path) -> Path:
    cm.use(size=8.0)
    nbb_a = cm.load_json(SRC_NBB)["multiperiod_nbb_dw"]["sweep_by_slice"]
    raw_19 = cm.load_json(SRC_SPATIO)["exp19b_nonuniform_grids_stockpiling"]

    dom_specs = [
        ("wber_T4_M10", r"Beer ($T\!=\!4$)"),
        ("wcso_T4_M10", r"Soup ($T\!=\!4$)"),
        ("wojc_T4_M10", r"OJ ($T\!=\!4$)"),
        ("wtna_T4_M7", r"Tuna ($T\!=\!4$)"),
        ("wber_T8_M10", r"Beer ($T\!=\!8$)"),
        ("wber_T12_M10", r"Beer ($T\!=\!12$)"),
    ]
    dom_rows = []
    for sk, lbl in dom_specs:
        rec = nbb_a[sk]["lm_3.0"]
        assert int(rec["ferro_errors"]) == 0 and int(rec["nbb_errors"]) == 0
        n = float(rec["n"])
        dom_rows.append((
            lbl,
            float(rec["ferro_fix_ratio"]["mean"]),
            float(rec["ferro_fix_ratio"]["std"]) / np.sqrt(n),
            float(rec["nbb_fix_ratio"]["mean"]),
            float(rec["nbb_fix_ratio"]["std"]) / np.sqrt(n),
        ))

    assert int(raw_19["corollary1c_audit"]["total_errors"]) == 0
    recs_19 = raw_19["records"]
    gammas = sorted({float(r["gamma_stock"]) for r in recs_19})
    pos_rows = []
    for g in gammas:
        emp = [r for r in recs_19 if r["grid_mode"] == "empirical_quantile" and abs(float(r["gamma_stock"]) - g) < 1e-9]
        uni = [r for r in recs_19 if r["grid_mode"] == "uniform" and abs(float(r["gamma_stock"]) - g) < 1e-9]
        assert all(int(r["cor1c_n_errors"]) == 0 for r in emp + uni)
        f_emp = np.asarray([float(r["naive_qpbo_fix_ratio"]) for r in emp], dtype=float)
        n_emp = np.asarray([float(r["nbb_qpbo_fix_ratio"]) for r in emp], dtype=float)
        n_uni = np.asarray([float(r["nbb_qpbo_fix_ratio"]) for r in uni], dtype=float)
        pos_rows.append((
            rf"$\Gamma\!=\!{g:.1f}$",
            float(f_emp.mean()),
            float(f_emp.std(ddof=1) / np.sqrt(len(f_emp))),
            float(n_emp.mean()),
            float(n_emp.std(ddof=1) / np.sqrt(len(n_emp))),
            float(n_uni.mean()),
        ))

    y_dom = np.array([8.8, 7.8, 6.8, 5.8, 4.8, 3.8], dtype=float)
    y_pos = np.array([2.2, 1.2, 0.2], dtype=float)
    ylim = (-0.50, 9.50)

    fig = plt.figure(figsize=(PANEL_W * cm.MM, PANEL_H * cm.MM), facecolor=cm.C.white, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.015, h_pad=0.020, wspace=0.015, hspace=0.020)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.13, 0.87])
    ax_grp = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])
    cm.clean_ax(ax)

    ax.axvline(0.0, color=cm.C.faint, linewidth=0.75, zorder=0)
    ax.axvline(1.0, color=cm.C.faint, linewidth=0.75, zorder=0)
    ax.axhline(3.00, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)

    for y, (_, f_m, f_se, n_m, n_se) in zip(y_dom, dom_rows):
        ax.plot([f_m, n_m], [y, y], color=cm.C.silver, linewidth=1.25, zorder=2)
        ax.errorbar([f_m], [y], xerr=[[min(f_m, f_se)], [min(1.0 - f_m, f_se)]], fmt="o", color=cm.C.vermilion, markersize=3.8, markerfacecolor=cm.C.white, markeredgecolor=cm.C.vermilion, markeredgewidth=0.95, elinewidth=0.75, capsize=1.4, zorder=4)
        ax.errorbar([n_m], [y], xerr=[[min(n_m, n_se)], [min(1.0 - n_m, n_se)]], fmt="s", color=cm.C.green, markersize=3.9, markerfacecolor=cm.C.green, markeredgecolor=cm.C.white, markeredgewidth=0.45, elinewidth=0.75, capsize=1.4, zorder=5)

    for y, (_, f_m, f_se, n_m, n_se, u_m) in zip(y_pos, pos_rows):
        ax.plot([f_m, n_m], [y, y], color=cm.C.silver, linewidth=1.25, zorder=2)
        ax.errorbar([f_m], [y], xerr=[[min(f_m, f_se)], [min(1.0 - f_m, f_se)]], fmt="o", color=cm.C.vermilion, markersize=3.8, markerfacecolor=cm.C.white, markeredgecolor=cm.C.vermilion, markeredgewidth=0.95, elinewidth=0.75, capsize=1.4, zorder=4)
        ax.plot([u_m], [y - 0.25], marker="D", markersize=3.0, markerfacecolor=cm.C.white, markeredgecolor=cm.C.green, markeredgewidth=0.85, linestyle="None", zorder=4)
        ax.errorbar([n_m], [y], xerr=[[min(n_m, n_se)], [min(1.0 - n_m, n_se)]], fmt="s", color=cm.C.green, markersize=3.9, markerfacecolor=cm.C.green, markeredgecolor=cm.C.white, markeredgewidth=0.45, elinewidth=0.75, capsize=1.4, zorder=5)

    ax_grp.set_xlim(0.0, 1.0)
    ax_grp.set_ylim(*ylim)
    ax_grp.axis("off")
    _draw_left_group_bracket(ax_grp, float(y_dom[-1]) - 0.34, float(y_dom[0]) + 0.34, r"Dominick's ($\lambda_{\mathrm{menu}}\!=\!3$)")
    _draw_left_group_bracket(ax_grp, float(y_pos[-1]) - 0.36, float(y_pos[0]) + 0.34, "5 POS\ngrids")

    handles = [
        Line2D([0], [0], color=cm.C.vermilion, ls="None", marker="o", ms=3.8, mfc=cm.C.white, mec=cm.C.vermilion, mew=0.95, label="Ferro QPBO-P"),
        Line2D([0], [0], color=cm.C.green, ls="None", marker="s", ms=3.8, mfc=cm.C.green, mec=cm.C.white, mew=0.45, label="NBB-DW"),
        Line2D([0], [0], color=cm.C.green, ls="None", marker="D", ms=3.1, mfc=cm.C.white, mec=cm.C.green, mew=0.85, label="Uniform grid"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.30, 1.01), ncol=3, frameon=False, fontsize=6.8, handletextpad=0.20, columnspacing=0.60, borderaxespad=0.15)

    ax.set_yticks(list(y_dom) + list(y_pos))
    ax.set_yticklabels([r[0] for r in dom_rows] + [r[0] for r in pos_rows], fontsize=6.9)
    ax.tick_params(axis="y", length=0.0, pad=2.5)
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator([0.0, 0.25, 0.50, 0.75, 1.00]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.00", "0.25", "0.50", "0.75", "1.00"]))
    ax.set_xlabel("Exact fixing share", fontsize=8.0)

    return cm.save_pdf(fig, out_dir, "fig06a_nbb_dw_dumbbell")


def build_fig06b(out_dir: Path) -> Path:
    cm.use(size=8.0)
    raw17 = cm.load_json(SRC_RANK)["exp_17d_temporal_rlt1_phase"]
    assert int(raw17["corollary1c_audit"]["total_errors"]) == 0
    assert int(raw17["corollary1c_audit"]["total_fixings_audited"]) == 8992

    cells = raw17["phase_diagram_cells"]
    lambdas = sorted({float(c["lambda_menu"]) for c in cells})
    etas = sorted({float(c["eta_potts"]) for c in cells})
    grid = np.zeros((len(etas), len(lambdas)), dtype=float)
    for c in cells:
        grid[etas.index(float(c["eta_potts"])), lambdas.index(float(c["lambda_menu"]))] = float(c["rlt_fix_mean"])

    crit = raw17["critical_eta_by_lambda"]
    eta90 = np.asarray([float(crit[f"lm{int(lm)}"]["eta_star_90pct"]) for lm in lambdas], dtype=float)
    eta50 = np.asarray([float(crit[f"lm{int(lm)}"]["eta_star_50pct"]) for lm in lambdas], dtype=float)

    cmap = mcolors.LinearSegmentedColormap.from_list("cor_blue_seq", ["#F7FAFC", "#D4E5F2", "#7DB1D6", cm.C.blue])
    fig, ax = cm.figure_sub2(height_mm=PANEL_H)

    x_idx = np.arange(len(lambdas), dtype=float)
    x_edges = np.arange(len(lambdas) + 1, dtype=float) - 0.5
    y_edges = np.array([-0.125, 0.125, 0.375, 0.625, 0.875, 1.125], dtype=float)

    mesh = ax.pcolormesh(x_edges, y_edges, grid, cmap=cmap, vmin=0.0, vmax=1.0, edgecolors=cm.C.white, linewidth=0.65, zorder=1)
    ax.plot(
        x_idx, eta50, color=cm.C.amber, linestyle="--", linewidth=1.40, marker="s", markersize=3.8,
        markerfacecolor=cm.C.white, markeredgecolor=cm.C.amber, markeredgewidth=0.95,
        path_effects=[patheffects.withStroke(linewidth=2.3, foreground=cm.C.white)], zorder=4,
    )
    ax.plot(x_idx, eta90, color=cm.C.white, linestyle="-", linewidth=2.5, zorder=5)
    ax.plot(x_idx, eta90, color=cm.C.black, linestyle="-", linewidth=1.40, marker="o", markersize=3.9, markerfacecolor=cm.C.black, markeredgecolor=cm.C.white, markeredgewidth=0.55, zorder=6)

    halo_light = [patheffects.withStroke(linewidth=2.0, foreground=cm.C.white)]
    halo_dark = [patheffects.withStroke(linewidth=2.4, foreground=cm.C.white)]
    cm.annotate_neutral(ax, r"$\eta^*(50\%)$", (2.0, 0.50), color=cm.C.ink, fontsize=7.1, path_effects=halo_light, zorder=7)
    cm.annotate_neutral(ax, r"$\eta^*(90\%)$", (3.06, 0.145), color=cm.C.ink, fontsize=7.0, path_effects=halo_dark, zorder=7)

    ax.text(3.0, 0.0, f"{int(round(100 * grid[0, 3]))}%", color=cm.C.white, fontsize=7.0, ha="center", va="center", zorder=7)
    ax.text(2.0, 0.235, f"{100 * grid[1, 2]:.1f}%", color=cm.C.white, fontsize=7.0, ha="center", va="center", zorder=7)
    cm.annotate_neutral(ax, f"{100 * grid[4, 3]:.1f}%", (3.0, 1.0), color=cm.C.ink, fontsize=7.0, zorder=7)
    cm.annotate_neutral(ax, f"{100 * grid[4, 0]:.1f}%", (0.0, 1.0), color=cm.C.ink, fontsize=7.0, zorder=7)

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.060, pad=0.035)
    cbar.outline.set_linewidth(0.55)
    cbar.outline.set_edgecolor(cm.C.ink)
    cbar.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cbar.set_ticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    cbar.ax.tick_params(labelsize=7.0, length=2.2, width=0.55, colors=cm.C.ink)
    cbar.set_label("Exact fixing share", fontsize=8.0, labelpad=3.0)

    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{int(lm)}" for lm in lambdas], fontsize=7.0)
    ax.set_yticks(etas)
    ax.set_yticklabels([f"{et:.2f}" for et in etas], fontsize=7.0)
    ax.set_xlim(-0.5, len(lambdas) - 0.5)
    ax.set_ylim(-0.125, 1.125)
    ax.set_xlabel(r"Menu-cost weight $\lambda_{\mathrm{menu}}$", fontsize=7.9)
    ax.set_ylabel(r"Non-additive Potts share $\eta$", fontsize=8.0)

    return cm.save_pdf(fig, out_dir, "fig06b_temporal_rlt1_phase")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 6 (multi-period NBB-DW & Temporal RLT-1 phase diagram).")
    build_fig06a(out_dir)
    build_fig06b(out_dir)


if __name__ == "__main__":
    main()
