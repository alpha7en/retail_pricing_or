"""Figure 4: Polyhedral crossover at K=8, MILP hardness wall, and dual-valid QCR (Sec. 4.2-4.3).

Generates 4 standalone vector PDFs (80.0 x 58.0 mm) in `experiments/figures/out/`:
  - `fig04a_k8_hierarchy.pdf`   (K=8 valid relaxation hierarchy vs invalid CB regret)
  - `fig04b_rank_crossover.pdf` (Centered-rank crossover r=1..7, m=0 & m=5, rho_osc, kernels)
  - `fig04c_highs_wall.pdf`     (Monolithic HiGHS solve times vs residual-gap wall)
  - `fig04d_qcr_paired.pdf`     (Dual-valid QCR vs HiGHS McCormick paired dumbbell)

Usage: python -I experiments/figures/fig04_polyhedral.py [--out-dir DIR]
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SRC_K8_SUM = "polyhedral_crossover/k8_and_qcr_summary.json"
SRC_K8_RUNS = "polyhedral_crossover/k8_and_qcr_runs.jsonl"
SRC_SHIELDS = "multiperiod_rlt1/rlt1_shields.json"
SRC_RANK = "polyhedral_crossover/rank_crossover_and_rlt1.json"
SRC_FRONTIERS = "polyhedral_crossover/frontiers.json"
SRC_ANYTIME = "persistence_audit/binary_bqp_anytime.jsonl"

PANEL_W = cm.W_SUB2
PANEL_H = cm.H_SUB2


def _centered_kernel_matrix(rank_r: int, K: int = 8) -> np.ndarray:
    """Rank-r centered orthonormal symmetric kernel matrix P^(r) with ||P^(r)||_F = 1."""
    d = np.linspace(0.0, 0.35, K, dtype=np.float64)
    H_K = np.eye(K, dtype=np.float64) - np.ones((K, K), dtype=np.float64) / float(K)
    d_c = H_K @ d
    u1 = d_c / float(np.linalg.norm(d_c))
    thr = (d >= 0.249).astype(np.float64)
    t_c = H_K @ thr
    t_c = t_c - float(np.dot(t_c, u1)) * u1
    u2 = t_c / float(np.linalg.norm(t_c))
    cols = [u1, u2]
    grid = np.linspace(-1.0, 1.0, K, dtype=np.float64)
    for deg in range(2, K + 4):
        v = H_K @ (grid ** deg)
        for u in cols:
            v = v - float(np.dot(v, u)) * u
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            cols.append(v / nv)
        if len(cols) == K - 1:
            break
    U = np.column_stack(cols)
    U_r = U[:, :rank_r]
    return (U_r @ U_r.T) / math.sqrt(float(rank_r))


def build_fig04a(out_dir: Path) -> Path:
    cm.use(size=8.0)
    k8 = cm.load_json(SRC_K8_SUM)["k8_crossover"]
    m15 = cm.load_json(SRC_SHIELDS)["exp1_k8_polyhedral_crossover"]

    assert int(k8["n_total"]) == 150
    for bkey, bval in m15["bound_violations"].items():
        assert int(bval) == 0, f"Bound violation in {bkey}: {bval}"

    by_reg = k8["by_regime"]
    regimes = [
        ("K8_potts_mixed_m0", "Potts\n($m=0$)"),
        ("K8_potts_mixed_m5", "Potts\n($m=5$)"),
        ("K8_threshold_mixed_m5", "Thresh.\n($m=5$)"),
        ("K8_NC_bilinear_cannib_m0", "Bilinear\n($m=0$)"),
    ]
    for rk, _ in regimes:
        assert int(by_reg[rk]["n"]) == 30

    valid_series = [
        ("gap_oh_mccormick_pct", "OH-McC", cm.C.slate, "v", cm.C.white, cm.C.slate, 0.80, -0.29, 3.4),
        ("gap_stair0_pct", "Stair-0", cm.C.blue, "^", cm.C.white, cm.C.blue, 0.80, -0.18, 3.4),
        ("gap_stair1_pct", "Stair-1", cm.C.blue, "o", cm.C.blue, cm.C.white, 0.45, -0.07, 4.0),
        ("gap_sdp_pct", "SDP", cm.C.purple, "D", cm.C.white, cm.C.purple, 0.80, 0.04, 3.3),
        ("gap_sdp_tri_pct", "SDP+TRI", cm.C.purple, "s", cm.C.purple, cm.C.white, 0.45, 0.15, 3.8),
    ]
    cb_spec = ("cb_decoded_regret_pct", "CB (invalid)", cm.C.vermilion, "X", cm.C.vermilion, cm.C.white, 0.45, 0.31, 4.2)

    fig, ax = cm.figure_sub2(height_mm=PANEL_H)
    x_base = np.arange(len(regimes), dtype=float)

    for sep in (0.5, 1.5, 2.5):
        ax.axvline(sep, color=cm.C.faint, linewidth=0.75, zorder=0)
    for xb in x_base:
        ax.axvspan(xb + 0.23, xb + 0.40, color=cm.C.paper, linewidth=0.0, zorder=0)
        ax.axvline(xb + 0.23, color=cm.C.silver, linewidth=0.45, linestyle=":", zorder=1)
    ax.axhline(0.0, color=cm.C.silver, linewidth=0.60, linestyle=":", zorder=1)

    handles = []
    for key, lbl, col, mk, mfc, mec, mew, dx, ms in [*valid_series, cb_spec]:
        means = np.asarray([max(0.0, float(by_reg[rk][key]["mean"])) for rk, _ in regimes], dtype=float)
        ses = np.asarray([float(by_reg[rk][key]["std"]) / np.sqrt(float(by_reg[rk][key]["n"])) for rk, _ in regimes], dtype=float)
        ax.errorbar(
            x_base + dx, means, yerr=[np.minimum(means, ses), ses],
            fmt=mk, color=col, markersize=ms, markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew,
            elinewidth=0.75, capsize=1.3,
            zorder=5 if key in ("gap_stair1_pct", "gap_sdp_tri_pct", "cb_decoded_regret_pct") else 4,
        )
        handles.append(Line2D([0], [0], color=col, linestyle="None", marker=mk, markersize=ms, markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew, label=lbl))

    s1_pm5 = float(by_reg["K8_potts_mixed_m5"]["gap_stair1_pct"]["mean"])
    sd_pm5 = float(by_reg["K8_potts_mixed_m5"]["gap_sdp_tri_pct"]["mean"])
    s1_tm5 = float(by_reg["K8_threshold_mixed_m5"]["gap_stair1_pct"]["mean"])
    sd_tm5 = float(by_reg["K8_threshold_mixed_m5"]["gap_sdp_tri_pct"]["mean"])

    cm.annotate_neutral(ax, f"{s1_pm5:.1f}%", (1.0 - 0.07, s1_pm5 + 0.85), color=cm.C.ink, fontsize=6.6, va="bottom")
    cm.annotate_neutral(ax, f"{sd_pm5:.1f}%", (1.0 + 0.20, sd_pm5 * 1.38), color=cm.C.ink, fontsize=6.6, ha="right", va="bottom")
    cm.annotate_neutral(ax, f"{s1_tm5:.1f}%", (2.0 - 0.07, 8.8), color=cm.C.ink, fontsize=6.6, va="top")
    cm.annotate_neutral(ax, f"{sd_tm5:.1f}%", (2.0 + 0.20, 2.55), color=cm.C.ink, fontsize=6.6, ha="right", va="top")

    ax.set_yscale("symlog", linthresh=2.0, linscale=0.65)
    yticks = [0, 1, 5, 10, 25, 50, 100, 200]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in yticks]))
    ax.yaxis.set_minor_locator(FixedLocator([]))

    ax.set_xlim(-0.48, 3.48)
    ax.set_ylim(-0.35, 320.0)
    ax.set_xticks(x_base)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=7.0, linespacing=1.35)
    ax.set_ylabel("Gap / CB regret (%)")
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False, fontsize=6.6, handletextpad=0.22, columnspacing=0.65, labelspacing=0.22)

    return cm.save_pdf(fig, out_dir, "fig04a_k8_hierarchy")


def build_fig04b(out_dir: Path) -> Path:
    cm.use(size=8.0)
    raw17 = cm.load_json(SRC_RANK)["exp_17c_polyhedral_rank_crossover"]
    assert int(raw17["total_bound_violations"]) == 0

    m0, m5 = raw17["summary_by_m"]["m0"], raw17["summary_by_m"]["m5"]
    rows0, rows5 = m0["by_rank"], m5["by_rank"]
    rho_map = raw17["rho_osc_by_rank"]

    ranks = np.asarray([int(r["rank_cent"]) for r in rows0], dtype=float)
    n0 = np.asarray([float(r["n"]) for r in rows0], dtype=float)
    s1_0 = np.asarray([float(r["gap_stair1_mean"]) for r in rows0], dtype=float)
    se_s1_0 = np.asarray([float(r["gap_stair1_std"]) for r in rows0], dtype=float) / np.sqrt(n0)
    sdp_0 = np.asarray([float(r["gap_sdp_tri_mean"]) for r in rows0], dtype=float)
    se_sdp_0 = np.asarray([float(r["gap_sdp_tri_std"]) for r in rows0], dtype=float) / np.sqrt(n0)

    s1_5 = np.asarray([float(r["gap_stair1_mean"]) for r in rows5], dtype=float)
    sdp_5 = np.asarray([float(r["gap_sdp_tri_mean"]) for r in rows5], dtype=float)

    r_star_m0 = float(m0["r_star_continuous"])
    r_star_m5 = float(m5["r_star_continuous"])
    y_star_m0 = float(np.interp(r_star_m0, ranks, s1_0))

    fig, ax = cm.figure_sub2(height_mm=PANEL_H)
    ax.axvspan(r_star_m5, r_star_m0, color=cm.C.faint, alpha=0.75, linewidth=0.0, zorder=0)
    ax.axvline(r_star_m5, color=cm.C.slate, linestyle="-.", linewidth=0.80, zorder=1)
    ax.axvline(r_star_m0, color=cm.C.ink, linestyle=":", linewidth=0.90, zorder=1)

    ax.plot(ranks, sdp_5, color=cm.C.purple, linestyle=":", linewidth=0.95, alpha=0.85, marker="^", markersize=2.8, markerfacecolor=cm.C.white, markeredgecolor=cm.C.purple, markeredgewidth=0.70, zorder=3)
    ax.plot(ranks, s1_5, color=cm.C.blue, linestyle="-.", linewidth=0.95, alpha=0.85, marker="o", markersize=2.7, markerfacecolor=cm.C.white, markeredgecolor=cm.C.blue, markeredgewidth=0.70, zorder=3)

    ax.errorbar(ranks, sdp_0, yerr=se_sdp_0, color=cm.C.purple, linestyle="--", linewidth=1.30, marker="s", markersize=3.7, markerfacecolor=cm.C.white, markeredgecolor=cm.C.purple, markeredgewidth=0.90, elinewidth=0.70, capsize=1.5, zorder=4)
    ax.errorbar(ranks, s1_0, yerr=se_s1_0, color=cm.C.blue, linestyle="-", linewidth=1.35, marker="o", markersize=3.8, markerfacecolor=cm.C.blue, markeredgecolor=cm.C.white, markeredgewidth=0.45, elinewidth=0.70, capsize=1.5, zorder=5)
    ax.scatter([r_star_m0], [y_star_m0], marker="D", s=22, facecolor=cm.C.ink, edgecolor=cm.C.white, linewidth=0.55, zorder=6)

    ax.text(6.68, 19.8, "SDP+TRI", color=cm.C.purple, fontsize=7.1, ha="right", va="bottom")
    ax.text(6.50, 6.50, "Stair-1", color=cm.C.blue, fontsize=7.1, ha="center", va="bottom")

    cm.annotate_neutral(ax, "$m=0$", (6.40, 16.4), color=cm.C.ink, fontsize=6.8, ha="right")
    cm.annotate_neutral(ax, "$m=0$", (4.58, 7.25), color=cm.C.ink, fontsize=6.6, ha="center", va="bottom")
    cm.annotate_neutral(ax, "$m=5$", (6.95, 10.8), color=cm.C.slate, fontsize=6.8, ha="right")
    cm.annotate_neutral(ax, "$m=5$", (6.95, 2.2), color=cm.C.slate, fontsize=6.8, ha="right")

    cm.annotate_neutral(ax, f"$r^*={r_star_m5:.2f}$", (r_star_m5 - 0.10, 22.8), color=cm.C.slate, fontsize=6.8, ha="right", va="top")
    cm.annotate_neutral(ax, f"$r^*={r_star_m0:.2f}$", (r_star_m0 + 0.10, 22.8), color=cm.C.ink, fontsize=6.8, ha="left", va="top")

    ax.set_xlim(0.65, 7.35)
    ax.set_ylim(-0.6, 24.0)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7])
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel(r"Centered rank $r$")
    ax.set_ylabel("Relaxation gap (%)")

    ax_top = ax.twiny()
    ax_top.spines["top"].set_visible(True)
    ax_top.spines["top"].set_linewidth(0.65)
    ax_top.spines["top"].set_color(cm.C.ink)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks([1, 2, 3, 4, 5, 6, 7])
    ax_top.set_xticklabels([f"{float(rho_map[str(k)]):.2f}" for k in range(1, 8)], fontsize=6.8)
    ax_top.tick_params(axis="x", direction="out", width=0.65, length=2.4, pad=1.2, colors=cm.C.ink)
    ax_top.set_xlabel(r"Oscillation index $\rho_{\mathrm{osc}}(r)$", fontsize=7.6, labelpad=2.8)

    cmap_kern = mcolors.LinearSegmentedColormap.from_list("ink_div", ["#D8D8D8", "#FFFFFF", "#2B2B2B"])
    P1 = _centered_kernel_matrix(1, K=8)
    P7 = _centered_kernel_matrix(7, K=8)

    for rect, P_mat, lbl in (([0.04, 0.56, 0.16, 0.26], P1, r"$r\!=\!1$"), ([0.52, 0.61, 0.16, 0.26], P7, r"$r\!=\!7$")):
        ins = ax.inset_axes(rect)
        vmax = float(np.max(np.abs(P_mat)))
        ins.imshow(P_mat, cmap=cmap_kern, vmin=-vmax, vmax=vmax, interpolation="nearest")
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.55)
            sp.set_color(cm.C.ink)
        ins.set_xlabel(lbl, fontsize=6.6, labelpad=1.5, color=cm.C.ink)

    return cm.save_pdf(fig, out_dir, "fig04b_rank_crossover")


def _load_anytime_track02_gap(kind: str, m_val: int, k_val: int) -> tuple[float, float]:
    rows = cm.load_jsonl(SRC_ANYTIME)
    gaps: list[float] = []
    opts: list[bool] = []
    for rec in rows:
        if rec.get("sub") != "track02":
            continue
        if rec.get("kind") != kind or rec.get("M") != m_val or rec.get("K") != k_val:
            continue
        hs = rec["res"]["HiGHS_Stair"]
        opt10 = bool(hs.get("last", {}).get("proven_opt")) and float(hs["last_wall_s"]) <= 10.0
        opts.append(opt10)
        bests = [
            v["curve"]["10.0"]
            for v in rec["res"].values()
            if isinstance(v, dict) and isinstance(v.get("curve"), dict) and v["curve"].get("10.0") is not None
        ]
        hp = hs["curve"].get("10.0")
        if bests and hp is not None:
            bp = max(bests)
            gaps.append(100.0 * (bp - hp) / bp if bp > 0 else 0.0)
    assert gaps, f"No track02 records found for {kind}, M={m_val}, K={k_val}"
    return float(np.mean(gaps)), float(np.mean(opts))


def build_fig04c(out_dir: Path) -> Path:
    cm.use(size=8.0)
    qcr_wall = cm.load_json(SRC_K8_SUM)["qcr_and_highs_wall"]
    d09 = cm.load_json(SRC_FRONTIERS)["exp2_hardness_frontier"]

    wall = qcr_wall["highs_wall_30s"]["by_M_K"]
    qcr_cells = qcr_wall["qcr_track01"]["by_cell"]

    n_sparse_opt = sum(
        int(round(int(wall[k]["n_instances"]) * float(wall[k]["HiGHS_Stair_opt_30s_frac"])))
        for k in ("M40_K16", "M60_K16", "M40_K30")
    )
    assert n_sparse_opt == 60

    mix_rows = [
        r for r in d09["grid_records"]
        if abs(float(r["density"]) - 0.40) < 1e-6 and int(r["M"]) == 60 and int(r["K"]) == 16
    ]
    mix_gap = float(np.mean([float(r["gap_10s_pct"]) for r in mix_rows]))
    potts_gap, _ = _load_anytime_track02_gap("potts", 40, 4)
    beer_gap, _ = _load_anytime_track02_gap("dominicks", 60, 8)
    d60_gap = 100.0 * float(qcr_cells["n60_ph0.45"]["safe_gap"]["HiGHS_McCormick_30s"]["mean"])
    d80_gap = 100.0 * float(qcr_cells["n80_ph0.45"]["safe_gap"]["HiGHS_McCormick_30s"]["mean"])

    opt_entries = [
        (r"$d=0.20\;(40,16)$", float(wall["M40_K16"]["HiGHS_Stair_wall_s"]["mean"])),
        (r"$d=0.20\;(60,16)$", float(wall["M60_K16"]["HiGHS_Stair_wall_s"]["mean"])),
        (r"$d=0.20\;(40,30)$", float(wall["M40_K30"]["HiGHS_Stair_wall_s"]["mean"])),
    ]
    gap_entries = [
        (r"$d=0.40\;(60,16)$, 10 s", mix_gap, "part"),
        (r"Potts $(40,4)$, 10 s", potts_gap, "wall"),
        (r"Dense $n=60$, 30 s", d60_gap, "wall"),
        (r"Beer $(60,8)$, 10 s", beer_gap, "wall"),
        (r"Dense $n=80$, 30 s", d80_gap, "wall"),
    ]

    fig = plt.figure(figsize=(PANEL_W * cm.MM, PANEL_H * cm.MM), facecolor=cm.C.white, layout="constrained")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[3.0, 5.0], hspace=0.22)
    ax_t = fig.add_subplot(gs[0])
    ax_g = fig.add_subplot(gs[1])
    cm.clean_ax(ax_t)
    cm.clean_ax(ax_g)

    yt = np.arange(len(opt_entries) - 1, -1, -1, dtype=float)
    ax_t.axvline(0.0, color=cm.C.faint, lw=0.75, zorder=0)
    for y, (_, t_val) in zip(yt, opt_entries):
        ax_t.hlines(y, 0.0, t_val, color=cm.C.blue, lw=1.6, zorder=2)
        ax_t.plot([t_val], [y], marker="o", ms=4.2, mfc=cm.C.blue, mec=cm.C.white, mew=0.45, ls="None", zorder=3)
    cm.annotate_neutral(ax_t, "100% opt (60/60)", (3.95, 2.0), color=cm.C.slate, fontsize=6.5, ha="right", style="italic")

    ax_t.set_yticks(yt)
    ax_t.set_yticklabels([e[0] for e in opt_entries], fontsize=6.7)
    ax_t.tick_params(axis="y", length=0.0, pad=2.5)
    ax_t.set_xlim(-0.12, 4.1)
    ax_t.set_ylim(-0.55, 2.55)
    ax_t.xaxis.set_major_locator(FixedLocator([0, 1, 2, 3, 4]))
    ax_t.set_xlabel("Solve time (s)", fontsize=7.4, labelpad=1.5)

    yg = np.arange(len(gap_entries) - 1, -1, -1, dtype=float)
    ax_g.axvline(0.0, color=cm.C.faint, lw=0.75, zorder=0)
    for y, (_, g_val, tier) in zip(yg, gap_entries):
        col = cm.C.amber if tier == "part" else cm.C.vermilion
        mk = "s" if tier == "part" else "^"
        mfc = cm.C.white if tier == "part" else cm.C.vermilion
        mec = cm.C.amber if tier == "part" else cm.C.white
        mew = 0.90 if tier == "part" else 0.45
        ax_g.hlines(y, 0.0, g_val, color=col, lw=1.6, zorder=2)
        ax_g.plot([g_val], [y], marker=mk, ms=4.2, mfc=mfc, mec=mec, mew=mew, ls="None", zorder=3)
    cm.annotate_neutral(ax_g, "67% opt", (mix_gap + 1.4, 4.0), color=cm.C.slate, fontsize=6.5, ha="left")
    cm.annotate_neutral(ax_g, "0% opt wall", (41.5, 2.85), color=cm.C.slate, fontsize=6.5, ha="right", style="italic")

    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([e[0] for e in gap_entries], fontsize=6.7)
    ax_g.tick_params(axis="y", length=0.0, pad=2.5)
    ax_g.set_xlim(-1.2, 42.5)
    ax_g.set_ylim(-0.55, 4.55)
    ax_g.xaxis.set_major_locator(FixedLocator([0, 10, 20, 30, 40]))
    ax_g.set_xlabel("Residual gap (%)", fontsize=7.4, labelpad=1.5)

    return cm.save_pdf(fig, out_dir, "fig04c_highs_wall")


def build_fig04d(out_dir: Path) -> Path:
    cm.use(size=8.0)
    raw_rows = cm.load_jsonl(SRC_K8_RUNS)
    qcr_rows = [r for r in raw_rows if r.get("block") in ("qcr_track01", "qcr_track04")]

    assert len(qcr_rows) == 100
    assert sum(1 for r in qcr_rows if bool(r["sdp_bound_violated"])) == 0
    assert sum(1 for r in qcr_rows if bool(r["oa_broke_sdp_at_iter1"])) == 54

    dense_groups: dict[tuple[int, float], list[dict]] = defaultdict(list)
    sparse_groups: dict[int, list[dict]] = defaultdict(list)
    for r in qcr_rows:
        if r["block"] == "qcr_track01":
            dense_groups[(int(r["n"]), float(r["p_halo"]))].append(r)
        else:
            sparse_groups[int(r["n"])].append(r)

    def _agg(recs: list[dict], g_key: str) -> tuple[float, float]:
        gs = np.asarray([100.0 * float(x["safe_normalized_gaps"][g_key]) for x in recs], dtype=float)
        return float(gs.mean()), float(gs.std(ddof=1) / np.sqrt(len(gs)))

    dense_specs = [
        ((80, 0.45), r"$n=80,\,p_{\mathrm{halo}}=0.45$"),
        ((80, 0.00), r"$n=80,\,p_{\mathrm{halo}}=0$"),
        ((60, 0.45), r"$n=60,\,p_{\mathrm{halo}}=0.45$"),
        ((60, 0.00), r"$n=60,\,p_{\mathrm{halo}}=0$"),
    ]
    sparse_specs = [(80, r"$n=80$"), (60, r"$n=60$"), (40, r"$n=40$")]
    sparse_ph_vals = {round(float(r["p_halo"]), 2) for recs in sparse_groups.values() for r in recs}
    sparse_tag = r"Sparse ($d=0.15,\,p_{\mathrm{halo}}=0.45$)" if sparse_ph_vals == {0.45} else "Sparse ($d=0.15$)"

    rows_d = [(lbl, *_agg(dense_groups[key], "HiGHS_McCormick_30s"), *_agg(dense_groups[key], "QCR_SDP_RR")) for key, lbl in dense_specs]
    rows_s = [(lbl, *_agg(sparse_groups[n_val], "HiGHS_McCormick_30s"), *_agg(sparse_groups[n_val], "QCR_SDP_RR")) for n_val, lbl in sparse_specs]

    y_d = np.array([6.8, 5.8, 4.8, 3.8], dtype=float)
    y_s = np.array([2.2, 1.2, 0.2], dtype=float)

    fig, ax = cm.figure_sub2(height_mm=PANEL_H)
    ax.axvline(0.0, color=cm.C.faint, linewidth=0.8, zorder=0)
    ax.axhline(3.05, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)

    for ys, rlist, is_dense in ((y_d, rows_d, True), (y_s, rows_s, False)):
        for y, (_, g_hi, se_hi, g_rr, se_rr) in zip(ys, rlist):
            ax.plot([g_rr, g_hi], [y, y], color=cm.C.silver, linewidth=1.25, zorder=2)
            ax.errorbar(
                [g_hi], [y], xerr=[[min(g_hi, se_hi)], [se_hi]],
                fmt="^", color=cm.C.vermilion, markersize=4.3,
                markerfacecolor=cm.C.vermilion if is_dense else cm.C.white,
                markeredgecolor=cm.C.white if is_dense else cm.C.vermilion,
                markeredgewidth=0.45 if is_dense else 0.90,
                elinewidth=0.75, capsize=1.5, zorder=4,
            )
            ax.errorbar(
                [g_rr], [y], xerr=[[min(g_rr, se_rr)], [se_rr]],
                fmt="o", color=cm.C.purple, markersize=3.7,
                markerfacecolor=cm.C.purple if is_dense else cm.C.white,
                markeredgecolor=cm.C.white if is_dense else cm.C.purple,
                markeredgewidth=0.45 if is_dense else 0.90,
                elinewidth=0.75, capsize=1.5, zorder=5,
            )

    cm.annotate_neutral(ax, "Dense ($d=0.50$)", (41.0, 5.75), color=cm.C.slate, fontsize=6.6, ha="right", style="italic")
    cm.annotate_neutral(ax, sparse_tag, (41.0, 1.80), color=cm.C.slate, fontsize=6.6, ha="right", style="italic")
    cm.annotate_neutral(ax, f"{rows_d[0][3]:.1f}% vs {rows_d[0][1]:.1f}%", (21.0, 7.22), color=cm.C.ink, fontsize=6.5, ha="center", va="bottom")

    handles = [
        Line2D([0], [0], color=cm.C.purple, ls="None", marker="o", ms=4.0, mfc=cm.C.purple, mec=cm.C.white, mew=0.4, label="QCR (SDP+RR)"),
        Line2D([0], [0], color=cm.C.vermilion, ls="None", marker="^", ms=4.2, mfc=cm.C.vermilion, mec=cm.C.white, mew=0.4, label="HiGHS McC (30 s)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.8, handletextpad=0.25, columnspacing=0.80)

    ax.set_yticks(list(y_d) + list(y_s))
    ax.set_yticklabels([r[0] for r in rows_d] + [r[0] for r in rows_s], fontsize=6.8)
    ax.tick_params(axis="y", length=0.0, pad=2.5)
    ax.set_xlim(-1.5, 42.5)
    ax.set_ylim(-0.45, 7.75)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Safe normalized gap (%)")

    return cm.save_pdf(fig, out_dir, "fig04d_qcr_paired")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 4 (polyhedral crossover, HiGHS wall, dual-valid QCR).")
    build_fig04a(out_dir)
    build_fig04b(out_dir)
    build_fig04c(out_dir)
    build_fig04d(out_dir)


if __name__ == "__main__":
    main()
