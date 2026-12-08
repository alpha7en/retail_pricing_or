"""Figure 8: Windowed matheuristic ablations and equal-CPU benchmarks (Sec. 6.2-6.4).

Generates 4 standalone vector PDFs (80.0 x 58.0 mm) in `experiments/figures/out/`:
  - `fig08a_al_ct_ablation.pdf`  (Identical-window ablation: Adaptive AL vs Linear, CT vs RB)
  - `fig08b_anytime_m150.pdf`    (Anytime dual-bound gap on Potts M=150, 5-60 s)
  - `fig08c_ct2d_60x8.pdf`       (60x8 calendar comparison, N=1,440: CT2D vs HiGHS & Global)
  - `fig08d_freeze_loss_log.pdf` (Window freeze loss Delta_freeze on log scale)

Usage: python -I experiments/figures/fig08_windowed.py [--out-dir DIR]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, MultipleLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SRC_ANYTIME = "windowed_tournament/anytime_and_ablation.json"
SRC_SINGLE = "windowed_tournament/single_period_windows.json"
SRC_SPATIO = "windowed_tournament/spatiotemporal_and_external.json"

PANEL_W = cm.W_SUB2
PANEL_H = cm.H_SUB2


def _pool_stats(d1: dict, d2: dict) -> tuple[float, float]:
    n1, m1, s1 = int(d1["n"]), float(d1["mean"]), float(d1["std"])
    n2, m2, s2 = int(d2["n"]), float(d2["mean"]), float(d2["std"])
    n = n1 + n2
    mean = (n1 * m1 + n2 * m2) / n
    var = (
        (n1 - 1) * s1 * s1
        + (n2 - 1) * s2 * s2
        + n1 * (m1 - mean) ** 2
        + n2 * (m2 - mean) ** 2
    ) / (n - 1)
    return mean, math.sqrt(var) / math.sqrt(n)


def build_fig08a(out_dir: Path) -> Path:
    cm.use(size=8.0)
    ab = cm.load_json(SRC_ANYTIME)["identical_windows_ablation"]
    cm.assert_dr_and_perr(ab, "fig08a")

    m60 = ab["by_M"]["M60"]["by_solver"]
    m100 = ab["by_M"]["M100"]["by_solver"]
    wilc = ab["pooled_wilcoxon_holm"]
    for key in (
        "pooled_AL_SA_vs_Linear_SA",
        "pooled_AL_dSB_vs_Linear_dSB",
        "pooled_AL_Noisy20_SA_vs_Linear_Noisy20_SA",
    ):
        assert int(wilc[key]["wins"]) == 20 and int(wilc[key]["n"]) == 20
    assert int(wilc["pooled_FO_HiGHS_CT_vs_RB_ctrl"]["wins"]) == 19

    def _pooled(solver_key: str) -> tuple[float, float]:
        return _pool_stats(m60[solver_key]["pen100_gap_pct"], m100[solver_key]["pen100_gap_pct"])

    fo_ct = _pooled("FO_HiGHS")
    fo_rb = _pooled("FO_HiGHS_RB_ctrl")
    pairs = [
        ("Noisy-SA", _pooled("AL_Noisy20_SA"), _pooled("Linear_Noisy20_SA")),
        ("dSB", _pooled("AL_dSB"), _pooled("Linear_dSB")),
        ("SA", _pooled("AL_SA"), _pooled("Linear_SA")),
    ]

    def _clip_xerr(mean: float, se: float) -> list[list[float]]:
        return [[min(mean, se)], [se]]

    fig = plt.figure(figsize=(PANEL_W * cm.MM, PANEL_H * cm.MM), facecolor=cm.C.white, layout="constrained")
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.11, 1.0], wspace=0.02)
    ax_br = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])
    cm.clean_ax(ax)

    ax.axvline(0.0, color=cm.C.faint, linewidth=0.80, zorder=0)
    ax.axhline(0.50, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)

    ax.errorbar([fo_rb[0]], [0.0], xerr=_clip_xerr(*fo_rb), fmt="^", color=cm.C.slate, ecolor=cm.C.slate, elinewidth=0.80, capsize=1.6, markersize=4.1, markerfacecolor=cm.C.white, markeredgecolor=cm.C.slate, markeredgewidth=0.90, zorder=4)

    for idx, (_name, al_st, lin_st) in enumerate(pairs, start=1):
        y = float(idx)
        ax.plot([al_st[0], lin_st[0]], [y, y], color=cm.C.silver, linewidth=1.25, zorder=2)
        ax.errorbar([al_st[0]], [y], xerr=_clip_xerr(*al_st), fmt="o", color=cm.C.blue, ecolor=cm.C.blue, elinewidth=0.80, capsize=1.6, markersize=4.1, markerfacecolor=cm.C.blue, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=5)
        ax.errorbar([lin_st[0]], [y], xerr=_clip_xerr(*lin_st), fmt="s", color=cm.C.vermilion, ecolor=cm.C.vermilion, elinewidth=0.80, capsize=1.6, markersize=3.9, markerfacecolor=cm.C.white, markeredgecolor=cm.C.vermilion, markeredgewidth=0.95, zorder=4)

    ax.errorbar([fo_ct[0]], [4.0], xerr=_clip_xerr(*fo_ct), fmt="^", color=cm.C.black, ecolor=cm.C.black, elinewidth=0.80, capsize=1.6, markersize=4.3, markerfacecolor=cm.C.black, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=5)

    ax_br.set_xlim(0.0, 1.0)
    ax_br.set_ylim(-0.55, 4.55)
    ax_br.axis("off")
    ax_br.plot([0.96, 0.72, 0.72, 0.96], [0.82, 0.82, 4.18, 4.18], color=cm.C.slate, lw=0.75)
    cm.annotate_neutral(ax_br, "CT", (0.34, 2.50), color=cm.C.ink, fontsize=6.9, rotation=90)
    ax_br.plot([0.96, 0.72, 0.72, 0.96], [-0.26, -0.26, 0.26, 0.26], color=cm.C.slate, lw=0.75)
    cm.annotate_neutral(ax_br, "RB", (0.34, 0.00), color=cm.C.slate, fontsize=6.9, rotation=90)

    handles = [
        Line2D([0], [0], color=cm.C.blue, ls="None", marker="o", ms=4.0, mfc=cm.C.blue, mec=cm.C.white, mew=0.4, label=r"AL ($\lambda_{2}>0$)"),
        Line2D([0], [0], color=cm.C.vermilion, ls="None", marker="s", ms=3.8, mfc=cm.C.white, mec=cm.C.vermilion, mew=0.9, label=r"Linear ($\lambda_{2}=0$)"),
        Line2D([0], [0], color=cm.C.black, ls="None", marker="^", ms=4.1, mfc=cm.C.black, mec=cm.C.white, mew=0.4, label="FO-HiGHS"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.46, 1.01), ncol=3, frameon=False, fontsize=6.6, handletextpad=0.18, columnspacing=0.52)

    ax.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax.set_yticklabels(["FO-HiGHS", "Noisy-SA", "dSB", "SA", "FO-HiGHS"], fontsize=6.9)
    ax.tick_params(axis="y", length=0.0, pad=2.5)
    ax.set_xlim(-1.8, 42.5)
    ax.set_ylim(-0.55, 4.55)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Gain-normalized gap (%, FO-HiGHS)")

    return cm.save_pdf(fig, out_dir, "fig08a_al_ct_ablation")


def build_fig08b(out_dir: Path) -> Path:
    cm.use(size=8.0)
    tourn = cm.load_json(SRC_ANYTIME)["anytime_tournament"]
    cm.assert_dr_and_perr(tourn, "fig08b")

    c150 = tourn["by_cell"]["hard_potts_large__M150"]
    ckpts = [int(t) for t in c150["checkpoints_s"]]
    t150 = np.asarray(ckpts, dtype=float)

    def _curve(method: str) -> np.ndarray:
        by_t = c150["by_method"][method]["by_t"]
        return np.asarray([float(by_t[str(t)]["rel_gap_vs_dual_pct"]["mean"]) for t in ckpts], dtype=float)

    y_highs = _curve("HiGHS_Stair")
    y_tabu = _curve("Global_Tabu")
    y_ct_al = _curve("CT_AL_SA")
    y_ct_fo = _curve("CT_FO_HiGHS")

    fig, ax = cm.figure_sub2(height_mm=PANEL_H)
    ax.plot(t150, y_highs, color=cm.C.black, linestyle="--", linewidth=1.35, marker="s", markersize=3.8, markerfacecolor=cm.C.white, markeredgecolor=cm.C.black, markeredgewidth=0.90, zorder=4)
    ax.plot(t150, y_tabu, color=cm.C.slate, linestyle=":", linewidth=1.25, marker="D", markersize=3.4, markerfacecolor=cm.C.slate, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=3)
    ax.plot(t150, y_ct_al, color=cm.C.green, linestyle="-.", linewidth=1.20, marker="^", markersize=3.8, markerfacecolor=cm.C.white, markeredgecolor=cm.C.green, markeredgewidth=0.85, zorder=5)
    ax.plot(t150, y_ct_fo, color=cm.C.blue, linestyle="-", linewidth=1.40, marker="o", markersize=3.9, markerfacecolor=cm.C.blue, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=6)

    ax.text(10.0, 6.95, "HiGHS-Stair", color=cm.C.black, fontsize=7.0, ha="left", va="center")
    ax.text(3.16, 4.34, "Global Tabu", color=cm.C.slate, fontsize=6.8, ha="left", va="bottom")
    ax.text(3.16, 3.62, "CT-AL-SA", color=cm.C.green, fontsize=6.6, ha="left", va="center")
    ax.text(3.16, 2.80, "CT-FO", color=cm.C.blue, fontsize=6.8, ha="left", va="center")

    cm.annotate_neutral(
        ax,
        f"60 s crossover\n({y_highs[-1]:.2f}% vs {y_ct_fo[-1]:.2f}%)",
        xy=(57.0, y_highs[-1] * 0.98),
        xytext=(21.0, 2.26),
        textcoords="data",
        color=cm.C.ink,
        fontsize=6.5,
        arrowprops={"arrowstyle": "->", "color": cm.C.slate, "lw": 0.75, "mutation_scale": 7, "shrinkB": 2.0},
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3.0, 78.0)
    ax.set_ylim(1.90, 11.2)
    ax.xaxis.set_major_locator(FixedLocator([5, 15, 30, 60]))
    ax.xaxis.set_major_formatter(FixedFormatter(["5", "15", "30", "60"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10]))
    ax.yaxis.set_major_formatter(FixedFormatter(["2", "3", "5", "10"]))
    ax.yaxis.set_minor_locator(FixedLocator([2.5, 4, 6, 7, 8, 9]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Wall-clock time (s, 1 thread)")
    ax.set_ylabel("Gap vs. dual bound (%)")

    return cm.save_pdf(fig, out_dir, "fig08b_anytime_m150")


def build_fig08c(out_dir: Path) -> Path:
    cm.use(size=8.0)
    e19a = cm.load_json(SRC_SPATIO)["exp19a_2d_spatiotemporal"]
    cm.assert_dr_and_perr(e19a["summary_dom_60x8_t2s"], "fig08c:dom")
    cm.assert_dr_and_perr(e19a["summary_potts_60x8_t2s"], "fig08c:potts")

    dom = e19a["summary_dom_60x8_t2s"]["solvers"]
    potts = e19a["summary_potts_60x8_t2s"]["solvers"]
    assert int(e19a["summary_dom_60x8_t2s"]["n_seeds"]) == 8
    assert int(e19a["summary_potts_60x8_t2s"]["n_seeds"]) == 8
    assert float(dom["HiGHS_Stair"]["feas_rate"]) == 0.0
    assert float(potts["HiGHS_Stair"]["feas_rate"]) == 0.0

    fl_highs_30 = float(e19a["flagship_potts_60x8_anytime_2_10_30s"]["solvers"]["HiGHS_Stair"]["by_t"]["30"]["profit"]) / 1e3

    def _mean_se(solvers: dict, key: str) -> tuple[float, float]:
        s = solvers[key]["profit_if_feas"]
        return float(s["mean"]) / 1e3, (float(s["std"]) / math.sqrt(int(s["n"]))) / 1e3

    series = [
        ("CT2D_FO_HiGHS", "CT2D-FO", cm.C.blue, "o", cm.C.blue, cm.C.white, 0.45, -0.15, 4.0),
        ("CT2D_AL_Noisy20_SA", r"CT2D ($L\!=\!20$)", cm.C.blue, "o", cm.C.white, cm.C.blue, 0.90, 0.00, 3.8),
        ("Global_Tabu", "Global Tabu", cm.C.slate, "D", cm.C.slate, cm.C.white, 0.45, 0.15, 3.6),
        ("Global_Discrete_SA", "Global SA", cm.C.amber, "^", cm.C.white, cm.C.amber, 0.90, 0.30, 4.0),
    ]

    fig = plt.figure(figsize=(PANEL_W * cm.MM, PANEL_H * cm.MM), facecolor=cm.C.white, layout="constrained")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[4.8, 0.95], hspace=0.04)
    ax_p = fig.add_subplot(gs[0])
    ax_inf = fig.add_subplot(gs[1], sharex=ax_p)
    cm.clean_ax(ax_p)
    cm.clean_ax(ax_inf)

    ax_p.spines["bottom"].set_visible(False)
    ax_p.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_p.axvline(0.5, color=cm.C.faint, linewidth=0.80, zorder=0)
    ax_inf.axvline(0.5, color=cm.C.faint, linewidth=0.80, zorder=0)

    for key, _lbl, col, mk, mfc, mec, mew, dx, ms in series:
        m_d, se_d = _mean_se(dom, key)
        m_p, se_p = _mean_se(potts, key)
        ax_p.errorbar([0.0 + dx, 1.0 + dx], [m_d, m_p], yerr=[se_d, se_p], fmt=mk, color=col, markersize=ms, markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew, elinewidth=0.80, capsize=1.5, zorder=5 if key.startswith("CT2D") else 4)

    ax_p.plot([1.0 - 0.30], [fl_highs_30], linestyle="None", marker="s", markersize=3.9, markerfacecolor=cm.C.black, markeredgecolor=cm.C.white, markeredgewidth=0.45, zorder=5)
    cm.annotate_neutral(ax_p, "30 s", (1.0 - 0.30, fl_highs_30 - 0.28), color=cm.C.ink, fontsize=6.5, ha="center", va="top")

    ax_p.set_ylim(4.75, 8.10)
    ax_p.yaxis.set_major_locator(FixedLocator([5, 6, 7, 8]))
    ax_p.set_ylabel("Global profit (×10³)")

    ax_inf.axhspan(-0.5, 0.5, color=cm.C.paper, linewidth=0.0, zorder=0)
    ax_inf.axhline(0.5, color=cm.C.silver, linestyle=":", linewidth=0.60, zorder=1)
    ax_inf.plot([0.0 - 0.30, 1.0 - 0.30], [0.0, 0.0], linestyle="None", marker="x", markersize=4.6, color=cm.C.vermilion, markeredgewidth=1.15, zorder=5)
    ax_inf.set_ylim(-0.5, 0.5)
    ax_inf.set_yticks([0.0])
    ax_inf.set_yticklabels(["0/8"], fontsize=6.7)
    ax_inf.tick_params(axis="y", length=0.0, pad=2.5)
    ax_inf.set_xlim(-0.50, 1.50)
    ax_inf.set_xticks([0.0, 1.0])
    ax_inf.set_xticklabels([r"Dominick's $60\times 8$", r"Hard Potts $60\times 8$"], fontsize=7.0)

    handles = [
        Line2D([0], [0], color=cm.C.blue, ls="None", marker="o", ms=3.9, mfc=cm.C.blue, mec=cm.C.white, mew=0.4, label="CT2D-FO"),
        Line2D([0], [0], color=cm.C.blue, ls="None", marker="o", ms=3.7, mfc=cm.C.white, mec=cm.C.blue, mew=0.9, label=r"CT2D ($L\!=\!20$)"),
        Line2D([0], [0], color=cm.C.slate, ls="None", marker="D", ms=3.5, mfc=cm.C.slate, mec=cm.C.white, mew=0.4, label="Global Tabu"),
        Line2D([0], [0], color=cm.C.amber, ls="None", marker="^", ms=3.9, mfc=cm.C.white, mec=cm.C.amber, mew=0.9, label="Global SA"),
        Line2D([0], [0], color=cm.C.vermilion, ls="None", marker="x", ms=4.2, mew=1.1, label="HiGHS (2 s)"),
        Line2D([0], [0], color=cm.C.black, ls="None", marker="s", ms=3.7, mfc=cm.C.black, mec=cm.C.white, mew=0.4, label="HiGHS (30 s)"),
    ]
    ax_p.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=3, frameon=False, fontsize=6.5, handletextpad=0.18, columnspacing=0.52, labelspacing=0.22)

    return cm.save_pdf(fig, out_dir, "fig08c_ct2d_60x8")


def build_fig08d(out_dir: Path) -> Path:
    cm.use(size=8.0)
    sw = cm.load_json(SRC_SINGLE)["exp2_window_sweep_selectors"]["regimes"]
    ws = [6, 8, 10]
    w_arr = np.asarray(ws, dtype=float)

    def _series(regime: str, sel: str) -> tuple[np.ndarray, np.ndarray]:
        n_s = int(sw[regime]["n_seeds"])
        means = np.asarray([float(sw[regime]["by_W"][str(w)]["selectors"][sel]["freeze_loss_vs_best_pct"]["mean"]) for w in ws], dtype=float)
        ses = np.asarray([float(sw[regime]["by_W"][str(w)]["selectors"][sel]["freeze_loss_vs_best_pct"]["std"]) / math.sqrt(n_s) for w in ws], dtype=float)
        return means, ses

    p_rb, p_rb_se = _series("hard_potts_large", "random_block")
    p_bb, p_bb_se = _series("hard_potts_large", "brand_block")
    p_gi, p_gi_se = _series("hard_potts_large", "greedy_impact")
    p_ct, p_ct_se = _series("hard_potts_large", "coupling_tabu")
    h_ct, h_ct_se = _series("hybrid_core", "coupling_tabu")

    fig, ax = cm.figure_sub2(height_mm=PANEL_H)
    ax.axhline(1e-3, color=cm.C.faint, linestyle=":", linewidth=0.75, zorder=0)

    def _log_err(means: np.ndarray, ses: np.ndarray) -> list[np.ndarray]:
        return [np.where(means > ses * 1.02, ses, 0.0), ses]

    ax.errorbar(w_arr - 0.16, p_rb, yerr=_log_err(p_rb, p_rb_se), color=cm.C.vermilion, linestyle="--", linewidth=1.15, marker="s", markersize=3.7, markerfacecolor=cm.C.white, markeredgecolor=cm.C.vermilion, markeredgewidth=0.90, elinewidth=0.75, capsize=1.5, zorder=4)
    ax.errorbar(w_arr, p_bb, yerr=_log_err(p_bb, p_bb_se), color=cm.C.ink, linestyle="-.", linewidth=1.10, marker="^", markersize=3.8, markerfacecolor=cm.C.white, markeredgecolor=cm.C.ink, markeredgewidth=0.85, elinewidth=0.75, capsize=1.5, zorder=4)
    ax.errorbar(w_arr + 0.16, p_gi, yerr=_log_err(p_gi, p_gi_se), color=cm.C.slate, linestyle=":", linewidth=1.15, marker="D", markersize=3.4, markerfacecolor=cm.C.slate, markeredgecolor=cm.C.white, markeredgewidth=0.45, elinewidth=0.75, capsize=1.5, zorder=4)

    w_ct_potts = np.asarray([6.0, 8.0, 10.12], dtype=float)
    ax.errorbar(w_ct_potts, p_ct, yerr=_log_err(p_ct, p_ct_se), color=cm.C.blue, linestyle="-", linewidth=1.40, marker="o", markersize=4.0, markerfacecolor=cm.C.blue, markeredgecolor=cm.C.white, markeredgewidth=0.45, elinewidth=0.75, capsize=1.5, zorder=5)

    ax.errorbar(w_arr[:2], h_ct[:2], yerr=_log_err(h_ct[:2], h_ct_se[:2]), color=cm.C.green, linestyle="-", linewidth=1.25, marker="v", markersize=3.9, markerfacecolor=cm.C.white, markeredgecolor=cm.C.green, markeredgewidth=0.90, elinewidth=0.75, capsize=1.5, zorder=5)
    assert h_ct[2] < 1e-10
    ax.plot([8.0, 9.86], [h_ct[1], 1.85e-4], color=cm.C.green, linestyle=":", linewidth=1.00, zorder=4)
    ax.plot([9.86], [1.85e-4], linestyle="None", marker="v", markersize=3.8, markerfacecolor=cm.C.white, markeredgecolor=cm.C.green, markeredgewidth=0.90, zorder=5)

    cm.annotate_neutral(ax, f"{p_ct[1]:.3f}%", (8.18, p_ct[1] * 1.18), color=cm.C.ink, fontsize=6.6, ha="left", va="bottom")
    cm.annotate_neutral(ax, f"{h_ct[1]:.4f}%", (7.80, h_ct[1] * 0.78), color=cm.C.ink, fontsize=6.6, ha="right", va="top")
    cm.annotate_neutral(ax, "0%", (9.50, 2.05e-4), color=cm.C.slate, fontsize=6.5, ha="right", va="center")

    ax.set_yscale("log")
    ax.set_xlim(5.40, 10.60)
    ax.set_ylim(9.0e-5, 11.5)
    ax.set_xticks(ws)
    ax.set_xticklabels(["6", "8", "10"])
    ax.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1.0, 10.0]))
    ax.yaxis.set_major_formatter(FixedFormatter([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$", r"$10$"]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Window size $W_{\mathrm{SKU}}$", fontsize=8.6)
    ax.set_ylabel(r"Freeze loss $\Delta_{\mathrm{freeze}}$ (%)", fontsize=8.6)

    handles = [
        Line2D([0], [0], color=cm.C.vermilion, ls="--", lw=1.1, marker="s", ms=3.5, mfc=cm.C.white, mec=cm.C.vermilion, mew=0.85, label="Random"),
        Line2D([0], [0], color=cm.C.blue, ls="-", lw=1.3, marker="o", ms=3.8, mfc=cm.C.blue, mec=cm.C.white, mew=0.40, label="CT (Potts)"),
        Line2D([0], [0], color=cm.C.ink, ls="-.", lw=1.1, marker="^", ms=3.6, mfc=cm.C.white, mec=cm.C.ink, mew=0.80, label="Brand"),
        Line2D([0], [0], color=cm.C.green, ls="-", lw=1.2, marker="v", ms=3.7, mfc=cm.C.white, mec=cm.C.green, mew=0.85, label="CT (Hybrid)"),
        Line2D([0], [0], color=cm.C.slate, ls=":", lw=1.1, marker="D", ms=3.3, mfc=cm.C.slate, mec=cm.C.white, mew=0.40, label="Greedy"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False, fontsize=6.6, handlelength=1.25, handletextpad=0.25, columnspacing=0.60, labelspacing=0.22)

    return cm.save_pdf(fig, out_dir, "fig08d_freeze_loss_log")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 8 (windowed matheuristics, anytime profile, CT2D 60x8, freeze loss).")
    build_fig08a(out_dir)
    build_fig08b(out_dir)
    build_fig08c(out_dir)
    build_fig08d(out_dir)


if __name__ == "__main__":
    main()
