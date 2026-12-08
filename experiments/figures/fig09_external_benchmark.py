"""Figure 9: External 50- and 500-SKU benchmark comparison (Sec. 7.1).

Generates 2 standalone vector PDFs (80.0 x 60.0 mm) in `experiments/figures/out/`:
  - `fig09a_ma500_m0_lollipop.pdf`  (Unconstrained MA_500 m=0 horizontal lollipop chart)
  - `fig09b_constrained_slopes.pdf` (Constrained stress trajectories m=1,3,5 on SA_50 & MA_500)

Usage: python -I experiments/figures/fig09_external_benchmark.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SRC_K8_SUM = "polyhedral_crossover/k8_and_qcr_summary.json"
SRC_SPATIO = "windowed_tournament/spatiotemporal_and_external.json"

PANEL_W = cm.W_SUB2
PANEL_H = 60.0


def build_fig09a(out_dir: Path) -> Path:
    cm.use(size=8.0)
    ma0 = cm.load_json(SRC_K8_SUM)["zenodo_perez2026"]["MA_500_full"]
    cm.assert_dr_and_perr(ma0, "fig09a")
    assert int(ma0["n_seeds"]) == 10
    assert int(ma0["Windowed_CT_heff_HiGHS"]["max_window_dw_qubits"]) <= 30

    pub = ma0["published"]
    ceil_kl = float(ma0["edge_drop_ceilings"]["published_KL_16clusters"]["true_global_profit"]) / 1e3
    ceil_ls = float(ma0["edge_drop_ceilings"]["published_LS_21clusters"]["true_global_profit"]) / 1e3

    dsa_mean = float(ma0["Discrete_SA"]["profit"]["mean"]) / 1e3
    dsa_sd = float(ma0["Discrete_SA"]["profit"]["std"]) / 1e3
    dsa_time = float(ma0["Discrete_SA"]["time_s"]["mean"])

    ct_fo_mean = float(ma0["Windowed_CT_heff_HiGHS"]["profit"]["mean"]) / 1e3
    ct_fo_sd = float(ma0["Windowed_CT_heff_HiGHS"]["profit"]["std"]) / 1e3

    ct_sa_mean = float(ma0["Windowed_CT_heff_Noisy20SA"]["profit"]["mean"]) / 1e3
    ct_sa_sd = float(ma0["Windowed_CT_heff_Noisy20SA"]["profit"]["std"]) / 1e3

    ls_h = float(pub["MA_500_LS_H"]["pub_global_profit"]) / 1e3
    kl_h = float(pub["MA_500_KL_H"]["pub_global_profit"]) / 1e3
    kl_q = float(pub["MA_500_KL_Q"]["pub_global_profit"]) / 1e3
    ls_q = float(pub["MA_500_LS_Q"]["pub_global_profit"]) / 1e3

    ratio_ls = ct_fo_mean / ls_h
    ratio_kl = ct_fo_mean / kl_h

    rows_top = [
        (f"Global SA ({dsa_time:.2f} s)", dsa_mean, dsa_sd, "cpu"),
        (r"CT-FO ($\!\leq\!30$ var)", ct_fo_mean, ct_fo_sd, "ct_fo"),
        (r"CT-SA ($L\!=\!20$)", ct_sa_mean, ct_sa_sd, "ct_sa"),
    ]
    rows_bot = [
        ("LS-H (21 cl.)", ls_h, 0.0, "ed_feas"),
        ("KL-H (16 cl.)", kl_h, 0.0, "ed_feas"),
        ("KL-Q (16 cl.)", kl_q, 0.0, "ed_inf"),
        ("LS-Q (21 cl.)", ls_q, 0.0, "ed_inf"),
    ]

    y_top = np.array([6.75, 5.75, 4.75], dtype=float)
    y_bot = np.array([3.00, 2.00, 1.00, 0.00], dtype=float)

    fig, ax = cm.figure(width_mm=PANEL_W, height_mm=PANEL_H)
    ax.axvline(0.0, color=cm.C.faint, linewidth=0.80, zorder=0)
    ax.axvspan(ceil_kl, ceil_ls, color=cm.C.faint, alpha=0.95, linewidth=0.0, zorder=0)
    ax.axvline(ceil_kl, color=cm.C.silver, linestyle=":", linewidth=0.65, zorder=1)
    ax.axvline(ceil_ls, color=cm.C.slate, linestyle="--", linewidth=0.90, zorder=1)
    ax.axhline(3.98, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)

    style_map = {
        "cpu": (cm.C.ink, "-", 1.40, "s", cm.C.ink, cm.C.white, 0.45, 4.3),
        "ct_fo": (cm.C.blue, "-", 1.65, "o", cm.C.blue, cm.C.white, 0.45, 4.6),
        "ct_sa": (cm.C.green, "-", 1.50, "D", cm.C.white, cm.C.green, 0.95, 4.0),
        "ed_feas": (cm.C.vermilion, "-", 1.45, "^", cm.C.vermilion, cm.C.white, 0.45, 4.6),
        "ed_inf": (cm.C.vermilion, ":", 1.25, "^", cm.C.white, cm.C.vermilion, 0.90, 4.3),
    }

    for ys, rlist in ((y_top, rows_top), (y_bot, rows_bot)):
        for y, (_lbl, val, sd, kind) in zip(ys, rlist):
            col, ls, lw, mk, mfc, mec, mew, ms = style_map[kind]
            ax.hlines(y, 0.0, val, color=col, linestyle=ls, linewidth=lw, zorder=2)
            ax.plot([val], [y], marker=mk, markersize=ms, markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew, linestyle="None", zorder=4)
            if sd > 0.5:
                ax.errorbar([val], [y], xerr=[sd], fmt="none", ecolor=cm.C.ink, elinewidth=0.75, capsize=1.4, zorder=3)

    cm.annotate_neutral(ax, f"Cluster oracles\n({ceil_kl:.0f}k–{ceil_ls:.0f}k)", (ceil_ls + 24.0, 0.50), color=cm.C.slate, fontsize=6.8, ha="left", va="center", linespacing=1.18)
    cm.bracket_neutral(ax, ceil_ls, ct_fo_mean, y=3.32, tick_h=0.14, text=rf"{ratio_ls:.2f}–{ratio_kl:.2f}$\times$", text_dy=0.10, color=cm.C.slate, fontsize=6.9, lw=0.70)
    cm.annotate_neutral(ax, "93–94% edges cut", (855.0, 1.98), color=cm.C.slate, fontsize=6.8, ha="right", va="center", style="italic")

    handles = [
        Line2D([0], [0], color=cm.C.slate, ls="--", lw=0.90, label="Oracle"),
        Line2D([0], [0], color=cm.C.vermilion, ls="None", marker="^", ms=4.2, mfc=cm.C.vermilion, mec=cm.C.white, mew=0.4, label="Feas. ED"),
        Line2D([0], [0], color=cm.C.vermilion, ls="None", marker="^", ms=4.0, mfc=cm.C.white, mec=cm.C.vermilion, mew=0.9, label="Infeas. QPU"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False, fontsize=6.8, handlelength=1.15, handletextpad=0.25, columnspacing=0.65)

    ax.set_yticks(list(y_top) + list(y_bot))
    ax.set_yticklabels([r[0] for r in rows_top] + [r[0] for r in rows_bot], fontsize=7.0)
    ax.tick_params(axis="y", length=0.0, pad=2.5)
    ax.set_xlim(-18.0, 875.0)
    ax.set_ylim(-0.55, 7.35)
    ax.xaxis.set_major_locator(FixedLocator([0, 200, 400, 600, 800]))
    ax.set_xlabel(r"Global profit ($\times 10^{3}$, $m=0$)", fontsize=7.8)

    return cm.save_pdf(fig, out_dir, "fig09a_ma500_m0_lollipop")


def build_fig09b(out_dir: Path) -> Path:
    cm.use(size=8.0)
    b19 = cm.load_json(SRC_SPATIO)["exp19c_constrained_zenodo_cor2026"]["benchmarks"]
    cm.assert_dr_and_perr(b19, "fig09b")

    ms_list = [1, 3, 5]
    x_pos = np.array([0.0, 1.0, 2.0], dtype=float)

    def _extract(prefix: str):
        tabu, fo, n20, ed_hi, ed_lo, highs_feas = [], [], [], [], [], []
        for m in ms_list:
            bk = b19[f"{prefix}_m{m}"]
            tabu.append(float(bk["solvers"]["Global_Tabu"]["final_profit"]) / 1e3)
            fo.append(float(bk["solvers"]["CT_FO_HiGHS"]["final_profit"]) / 1e3)
            n20.append(float(bk["solvers"]["CT_AL_Noisy20_SA"]["final_profit"]) / 1e3)
            highs_feas.append(bk["solvers"]["HiGHS_Stair"].get("final_profit") is not None)
            if prefix == "SA_50":
                v_ed = float(bk["competitor_cluster_edgedrop"]["KL_2cl"]["global_profit"]) / 1e3
                ed_hi.append(v_ed)
                ed_lo.append(v_ed)
            else:
                ed_hi.append(float(bk["competitor_cluster_edgedrop"]["LS_21cl"]["global_profit"]) / 1e3)
                ed_lo.append(float(bk["competitor_cluster_edgedrop"]["KL_16cl"]["global_profit"]) / 1e3)
        return (
            np.asarray(tabu, dtype=float),
            np.asarray(fo, dtype=float),
            np.asarray(n20, dtype=float),
            np.asarray(ed_hi, dtype=float),
            np.asarray(ed_lo, dtype=float),
            highs_feas,
        )

    sa_tabu, sa_fo, sa_n20, sa_ed, _, sa_hi = _extract("SA_50")
    ma_tabu, ma_fo, ma_n20, ma_ed_ls, ma_ed_kl, ma_hi = _extract("MA_500")
    assert all(sa_hi) and not any(ma_hi)

    trail_lo = min(1.0 - ma_fo[2] / ma_tabu[2], 1.0 - ma_n20[2] / ma_tabu[2]) * 100.0
    trail_hi = (1.0 - ma_fo[1] / ma_tabu[1]) * 100.0
    gain_m5_lo = min(ma_fo[2] / ma_ed_ls[2] - 1.0, ma_n20[2] / ma_ed_ls[2] - 1.0) * 100.0
    gain_m5_hi = max(ma_fo[2] / ma_ed_kl[2] - 1.0, ma_n20[2] / ma_ed_kl[2] - 1.0) * 100.0

    fig = plt.figure(figsize=(PANEL_W * cm.MM, PANEL_H * cm.MM), facecolor=cm.C.white, layout="constrained")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.15, 2.05], hspace=0.14)
    ax_sa = fig.add_subplot(gs[0])
    ax_ma = fig.add_subplot(gs[1], sharex=ax_sa)
    cm.clean_ax(ax_sa)
    cm.clean_ax(ax_ma)

    ax_sa.axhline(19.1906, color=cm.C.silver, linestyle="--", linewidth=0.75, zorder=2)
    ax_sa.plot(x_pos, sa_tabu, color=cm.C.ink, linestyle="--", linewidth=1.25, marker="s", markersize=3.9, markerfacecolor=cm.C.ink, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=3)
    ax_sa.plot(x_pos, sa_fo, color=cm.C.blue, linestyle="-", linewidth=1.35, marker="o", markersize=4.1, markerfacecolor=cm.C.blue, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=5)
    ax_sa.plot(x_pos + 0.06, sa_n20, color=cm.C.green, linestyle="None", marker="D", markersize=3.4, markerfacecolor=cm.C.white, markeredgecolor=cm.C.green, markeredgewidth=0.85, zorder=6)
    ax_sa.plot(x_pos, sa_ed, color=cm.C.vermilion, linestyle="-.", linewidth=1.25, marker="^", markersize=4.1, markerfacecolor=cm.C.vermilion, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=4)

    cm.annotate_neutral(ax_sa, r"$\mathrm{SA}_{50}$ ($\!\leq\!20$ var)", (0.02, 19.95), color=cm.C.ink, fontsize=6.8, ha="left", va="bottom")
    cm.annotate_neutral(ax_sa, "HiGHS: opt. (19.2k)", (2.18, 19.95), color=cm.C.slate, fontsize=6.7, ha="right", va="bottom", style="italic")

    ax_sa.set_ylim(15.5, 21.6)
    ax_sa.yaxis.set_major_locator(FixedLocator([16, 18, 20]))
    ax_sa.tick_params(axis="x", labelbottom=False)

    ax_ma.fill_between(x_pos, ma_ed_kl, ma_ed_ls, color=cm.C.vermilion, alpha=0.12, linewidth=0.0, zorder=1)
    ax_ma.plot(x_pos, ma_ed_kl, color=cm.C.vermilion, linestyle=":", linewidth=0.95, marker="^", markersize=3.5, markerfacecolor=cm.C.white, markeredgecolor=cm.C.vermilion, markeredgewidth=0.80, zorder=3)
    ax_ma.plot(x_pos, ma_ed_ls, color=cm.C.vermilion, linestyle="-.", linewidth=1.25, marker="^", markersize=4.1, markerfacecolor=cm.C.vermilion, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=4)
    ax_ma.plot(x_pos, ma_tabu, color=cm.C.ink, linestyle="--", linewidth=1.30, marker="s", markersize=4.0, markerfacecolor=cm.C.ink, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=4)
    ax_ma.plot(x_pos, ma_fo, color=cm.C.blue, linestyle="-", linewidth=1.40, marker="o", markersize=4.2, markerfacecolor=cm.C.blue, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=5)
    ax_ma.plot(x_pos + 0.06, ma_n20, color=cm.C.green, linestyle=":", linewidth=0.95, marker="D", markersize=3.5, markerfacecolor=cm.C.white, markeredgecolor=cm.C.green, markeredgewidth=0.85, zorder=6)

    ax_ma.annotate("", xy=(1.0, ma_tabu[1] - 18.0), xytext=(1.0, ma_fo[1] + 18.0), arrowprops={"arrowstyle": "<->", "color": cm.C.slate, "lw": 0.65, "mutation_scale": 5.5}, zorder=2)
    cm.annotate_neutral(ax_ma, f"−{trail_hi:.1f}%", (1.07, 0.5 * (ma_tabu[1] + ma_fo[1]) + 6.0), color=cm.C.ink, fontsize=6.8, ha="left", va="center")

    y_lo5, y_hi5 = ma_fo[2] + 22.0, ma_tabu[2] - 20.0
    ax_ma.plot([2.0, 2.0], [y_lo5, y_hi5], color=cm.C.slate, lw=0.65, zorder=2)
    ax_ma.plot([1.97, 2.03], [y_lo5, y_lo5], color=cm.C.slate, lw=0.65, zorder=2)
    ax_ma.plot([1.97, 2.03], [y_hi5, y_hi5], color=cm.C.slate, lw=0.65, zorder=2)
    cm.annotate_neutral(ax_ma, f"−{trail_lo:.1f}%", (1.92, 0.5 * (y_lo5 + y_hi5)), color=cm.C.ink, fontsize=6.8, ha="right", va="center")

    ax_ma.annotate("", xy=(2.0, ma_fo[2] - 18.0), xytext=(2.0, ma_ed_ls[2] + 18.0), arrowprops={"arrowstyle": "<->", "color": cm.C.slate, "lw": 0.65, "mutation_scale": 5.5}, zorder=2)
    cm.annotate_neutral(ax_ma, f"+{gain_m5_lo:.0f}–{gain_m5_hi:.0f}%", (1.92, 0.5 * (ma_fo[2] + ma_ed_ls[2])), color=cm.C.ink, fontsize=6.8, ha="right", va="center")

    cm.annotate_neutral(ax_ma, r"$\mathrm{MA}_{500}$ ($\!\leq\!30$ var)", (0.02, 710.0), color=cm.C.ink, fontsize=6.8, ha="left", va="bottom")
    cm.annotate_neutral(ax_ma, "HiGHS: 0% feas", (2.18, 224.0), color=cm.C.slate, fontsize=6.8, ha="right", va="bottom", style="italic")

    ax_ma.set_xlim(-0.22, 2.26)
    ax_ma.set_ylim(210.0, 775.0)
    ax_ma.yaxis.set_major_locator(FixedLocator([300, 450, 600, 750]))
    ax_ma.set_xticks(x_pos)
    ax_ma.set_xticklabels([r"$m=1$", r"$m=3$", r"$m=5$"], fontsize=7.0)
    ax_ma.set_xlabel("Global constraints", fontsize=7.8)
    fig.supylabel(r"Global profit ($\times 10^{3}$)", fontsize=7.6, color=cm.C.ink)

    handles = [
        Line2D([0], [0], color=cm.C.ink, ls="--", lw=1.2, marker="s", ms=3.6, mfc=cm.C.ink, mec=cm.C.white, mew=0.4, label="Global Tabu"),
        Line2D([0], [0], color=cm.C.blue, ls="-", lw=1.3, marker="o", ms=3.8, mfc=cm.C.blue, mec=cm.C.white, mew=0.4, label="CT-FO"),
        Line2D([0], [0], color=cm.C.green, ls=":", lw=1.0, marker="D", ms=3.3, mfc=cm.C.white, mec=cm.C.green, mew=0.8, label=r"CT-AL ($L\!=\!20$)"),
        Line2D([0], [0], color=cm.C.vermilion, ls="-.", lw=1.2, marker="^", ms=3.8, mfc=cm.C.vermilion, mec=cm.C.white, mew=0.4, label="Edge-Drop (LS/KL)"),
    ]
    ax_sa.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=False, fontsize=6.9, handlelength=1.25, handletextpad=0.30, columnspacing=0.90, labelspacing=0.20)

    return cm.save_pdf(fig, out_dir, "fig09b_constrained_slopes")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 9 (external 50- and 500-SKU benchmark).")
    build_fig09a(out_dir)
    build_fig09b(out_dir)


if __name__ == "__main__":
    main()
