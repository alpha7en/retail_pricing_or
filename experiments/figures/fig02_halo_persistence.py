"""Figure 2: Empirical halo, linear-penalty breakdown, DW-5 tightening, and HiGHS speedup (Sec. 3.2-3.5).

Generates 4 standalone vector PDFs (80.0 x 58.0 mm) in `experiments/figures/out/`:
  - `fig02a_pos_halo.pdf`         (Empirical halo share & guarded QPBO-P fixing across 6 POS panels)
  - `fig02b_linear_penalty.pdf`   (Linear-penalty existence sweep n=10 & exact MILP n=100 breakdown)
  - `fig02c_dw5_dotinterval.pdf`  (DW-5 dual-tightening ablation across 5 regimes)
  - `fig02d_highs_speedup.pdf`    (Single-threaded HiGHS preprocessing speedup & d >= 0.10 boundary)

Usage: python -I experiments/figures/fig02_halo_persistence.py [--out-dir DIR]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SRC_LAGRANGIAN = "persistence_audit/lagrangian_qpbo.json"
SRC_FRONTIERS = "polyhedral_crossover/frontiers.json"
SRC_POS = "empirical_pos/pos_structure.json"
SRC_MULTICAT = "empirical_pos/multicat_and_zenodo.json"
SRC_SUMMARY = "summary/track_summary.json"
SRC_K8_RUNS = "polyhedral_crossover/k8_and_qcr_runs.jsonl"

PANEL_W = cm.W_SUB2
PANEL_H = cm.H_SUB2


def _parse_ci(ci_str: str) -> tuple[float, float]:
    parts = ci_str.strip("[] ").split(";")
    return float(parts[0].strip()), float(parts[1].strip())


def build_fig02a(out_dir: Path) -> Path:
    cm.use(size=8.0)
    d13 = cm.load_json(SRC_MULTICAT)["part1_dominicks_multi_category_audit"]["categories"]
    d10 = cm.load_json(SRC_POS)["exp1_empirical_structure_audit"]["datasets"]

    rows = []
    dom_specs = [
        ("dominicks_beer", "Dom. Beer"),
        ("dominicks_canned_soup", "Dom. Soup"),
        ("dominicks_oj", "Dom. OJ"),
        ("dominicks_tuna", "Dom. Tuna"),
    ]
    for key, label in dom_specs:
        rec = d13[key]["dense_ols"]
        assert float(rec["qpbo_p"]["card"]["p_err"]) == 0.0
        fix_m5 = None
        if "m5" in rec["qpbo_p"]:
            assert float(rec["qpbo_p"]["m5"]["p_err"]) == 0.0
            fix_m5 = float(rec["qpbo_p"]["m5"]["fix_rate"])
        rows.append({
            "label": label,
            "f_halo": float(rec["structural"]["f_halo"]),
            "fix_m1": float(rec["qpbo_p"]["card"]["fix_rate"]),
            "fix_m5": fix_m5,
        })

    bf = d10["dunnhumby_breakfast_full"]["estimators"]["dense_ols"]
    rows.append({
        "label": "Breakfast",
        "f_halo": float(bf["f_halo"]),
        "fix_m1": float(bf["qpbo_p_card"]),
        "fix_m5": float(bf["qpbo_p_m5"]),
    })

    uci = d10["uci_online_retail_basket"]["structural"]
    rows.append({
        "label": "UCI Basket",
        "f_halo": float(uci["f_halo"]),
        "fix_m1": float(uci["qpbo_p_card"]),
        "fix_m5": None,
    })

    order_names = ["UCI Basket", "Breakfast", "Dom. Tuna", "Dom. OJ", "Dom. Soup", "Dom. Beer"]
    by_name = {r["label"]: r for r in rows}
    ordered = [by_name[n] for n in order_names]

    fig, ax = cm.figure_sub2(height_mm=PANEL_H)
    y = np.arange(len(ordered), dtype=float)

    ax.axhspan(-0.48, 0.48, color=cm.C.faint, alpha=0.85, linewidth=0.0, zorder=0)
    ax.axvline(100.0, color=cm.C.faint, linewidth=0.70, zorder=0)

    y_halo = y + 0.22
    y_m1 = y - 0.02
    y_m5 = y - 0.27

    f_vals = np.array([r["f_halo"] * 100.0 for r in ordered], dtype=float)
    m1_vals = np.array([r["fix_m1"] * 100.0 for r in ordered], dtype=float)

    ax.barh(y_halo, f_vals, height=0.21, color=cm.C.amber, edgecolor=cm.C.ink, linewidth=0.45, zorder=3)
    ax.barh(y_m1, m1_vals, height=0.21, color=cm.C.blue, edgecolor=cm.C.ink, linewidth=0.45, zorder=3)
    ax.scatter([0.0], [y_m1[0]], s=18, marker="o", facecolor=cm.C.blue, edgecolor=cm.C.ink, linewidths=0.55, clip_on=False, zorder=5)

    for yi_5, r in zip(y_m5, ordered):
        if r["fix_m5"] is None:
            if r["label"] == "Dom. Tuna":
                cm.annotate_neutral(ax, "n/a", (2.8, yi_5), color=cm.C.slate, fontsize=6.4, ha="left", va="center", style="italic")
            continue
        v5 = float(r["fix_m5"]) * 100.0
        ax.hlines(yi_5, 0.0, v5, color=cm.C.blue, linewidth=1.25, linestyle="-", zorder=4)
        ax.scatter([v5], [yi_5], s=22, marker="D", facecolors=cm.C.white, edgecolors=cm.C.blue, linewidths=1.05, zorder=5)

    cm.annotate_neutral(ax, f"{f_vals[0]:.1f}%", (f_vals[0] + 2.5, y_halo[0]), color=cm.C.ink, fontsize=6.7, ha="left", va="center")
    cm.annotate_neutral(ax, "0%", (4.8, y_m1[0]), color=cm.C.ink, fontsize=6.8, fontweight="bold", ha="left", va="center")
    bf_m5 = float(ordered[1]["fix_m5"]) * 100.0
    soup_m5 = float(ordered[4]["fix_m5"]) * 100.0
    cm.annotate_neutral(ax, f"{bf_m5:.0f}%", (bf_m5 + 4.2, y_m5[1]), color=cm.C.slate, fontsize=6.5, ha="left", va="center")
    cm.annotate_neutral(ax, f"{soup_m5:.0f}%", (soup_m5 + 4.2, y_m5[4]), color=cm.C.slate, fontsize=6.5, ha="left", va="center")

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in ordered], fontsize=7.0)
    ax.tick_params(axis="y", length=0.0, pad=2.8)
    ax.set_xlim(0.0, 121.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_ylim(-0.55, len(ordered) - 0.42)
    ax.set_xlabel("Share (%)")

    handles = [
        Patch(facecolor=cm.C.amber, edgecolor=cm.C.ink, linewidth=0.45, label=r"$f_{\mathrm{halo}}$"),
        Patch(facecolor=cm.C.blue, edgecolor=cm.C.ink, linewidth=0.45, label=r"fix ($m=1$)"),
        Line2D([0], [0], color=cm.C.blue, linewidth=1.25, marker="D", markersize=4.0, markerfacecolor=cm.C.white, markeredgecolor=cm.C.blue, markeredgewidth=1.0, label=r"fix ($m=5$)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False, fontsize=6.8, handlelength=1.15, handletextpad=0.46, columnspacing=0.72)

    return cm.save_pdf(fig, out_dir, "fig02a_pos_halo")


def build_fig02b(out_dir: Path) -> Path:
    cm.use(size=8.0)
    summary = cm.load_json(SRC_SUMMARY)
    c10_rows = summary["durham_c10"]
    c100_inv = summary["durham_c100"]

    x_c10 = np.array([float(r[0]) for r in c10_rows], dtype=float)
    y_c10 = np.array([float(r[2]) * 100.0 for r in c10_rows], dtype=float)
    cis = [_parse_ci(str(r[3])) for r in c10_rows]
    lo_c10 = np.array([c[0] * 100.0 for c in cis], dtype=float)
    hi_c10 = np.array([c[1] * 100.0 for c in cis], dtype=float)

    c100_recs = [r for r in cm.load_jsonl(SRC_K8_RUNS) if r.get("block") == "durham_c100"]

    stacks = []
    for ph in (0.0, 0.3):
        sub = [r for r in c100_recs if abs(float(r["p_halo"]) - ph) < 1e-9]
        n_tot = len(sub)
        assert n_tot > 0
        assert sum(1 for r in sub if r.get("proven")) == n_tot
        n_exists = sum(1 for r in sub if r["status"] == "proven_exists")
        n_plateau = sum(1 for r in sub if r["status"] != "proven_exists" and bool(r.get("flat_plateau")))
        n_strict_nc = n_tot - n_exists - n_plateau
        stacks.append({
            "p_halo": ph,
            "n_total": n_tot,
            "exists": 100.0 * n_exists / n_tot,
            "plateau": 100.0 * n_plateau / n_tot,
            "strict_nc": 100.0 * n_strict_nc / n_tot,
        })

    assert abs(stacks[0]["exists"] - float(c100_inv["p_halo_0.00_proven_exists_pct"])) < 1e-6
    assert int(c100_inv["p_halo_0.00_timeout_unproven"]) == 0
    assert int(c100_inv["p_halo_0.30_timeout_unproven"]) == 0

    d13 = cm.load_json(SRC_MULTICAT)["part1_dominicks_multi_category_audit"]["categories"]
    dom_f = [float(cat[est]["structural"]["f_halo"]) for cat in d13.values() for est in ("dense_ols", "sparse_omp")]
    halo_lo, halo_hi = min(dom_f), max(dom_f)

    fig = plt.figure(figsize=(PANEL_W * cm.MM, PANEL_H * cm.MM), facecolor=cm.C.white, layout="constrained")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.48, 1.05], hspace=0.22)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1])
    cm.clean_ax(ax_top)
    cm.clean_ax(ax_bot)

    ax_top.axvspan(halo_lo, halo_hi, color=cm.C.faint, alpha=0.88, linewidth=0.0, zorder=0)
    ax_top.axvline(halo_lo, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)
    ax_top.fill_between(x_c10, lo_c10, hi_c10, color=cm.C.slate, alpha=0.22, linewidth=0.0, zorder=2)
    ax_top.plot(x_c10, y_c10, color=cm.C.ink, linestyle="-", linewidth=1.30, marker="o", markersize=3.2, markerfacecolor=cm.C.white, markeredgecolor=cm.C.ink, markeredgewidth=0.85, zorder=4)

    cm.annotate_neutral(ax_top, r"$n=10$ sweep", (0.01, 31.0), color=cm.C.slate, fontsize=6.6, ha="left", va="bottom", style="italic")
    cm.annotate_neutral(ax_top, "Dom. halo", (0.46, 103.0), color=cm.C.slate, fontsize=6.5, ha="center", va="top", style="italic")
    cm.annotate_neutral(ax_top, f"{y_c10[-1]:.1f}%", (x_c10[-1], y_c10[-1] - 9.0), color=cm.C.ink, fontsize=6.7, ha="center", va="top")

    ax_top.set_xlim(-0.025, 0.555)
    ax_top.set_ylim(20.0, 108.0)
    ax_top.xaxis.set_major_locator(MultipleLocator(0.1))
    ax_top.set_yticks([40, 70, 100])
    ax_top.set_xlabel(r"Halo share $p_{\mathrm{halo}}$", fontsize=7.4, labelpad=1.2)
    ax_top.set_ylabel("Exists (%)", fontsize=7.4)

    y_b = np.array([1.0, 0.0], dtype=float)
    bar_h = 0.56
    ex_v = np.array([stacks[0]["exists"], stacks[1]["exists"]], dtype=float)
    pl_v = np.array([stacks[0]["plateau"], stacks[1]["plateau"]], dtype=float)
    nc_v = np.array([stacks[0]["strict_nc"], stacks[1]["strict_nc"]], dtype=float)

    ax_bot.barh(y_b, ex_v, height=bar_h, color=cm.C.green, edgecolor=cm.C.ink, linewidth=0.50, label="Exists", zorder=3)
    ax_bot.barh(y_b, pl_v, left=ex_v, height=bar_h, color=cm.C.amber, edgecolor=cm.C.ink, linewidth=0.50, label="Plateau", zorder=3)
    ax_bot.barh(y_b, nc_v, left=ex_v + pl_v, height=bar_h, color=cm.C.vermilion, edgecolor=cm.C.ink, linewidth=0.50, label="Strict nonconv.", zorder=3)

    ax_bot.text(ex_v[0] * 0.5, y_b[0], f"{ex_v[0]:.1f}%", color=cm.C.white, fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=5)
    ax_bot.text(ex_v[0] + nc_v[0] * 0.5, y_b[0], f"{nc_v[0]:.1f}%", color=cm.C.white, fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=5)
    ax_bot.text(ex_v[1] * 0.5, y_b[1], f"{ex_v[1]:.1f}%", color=cm.C.white, fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=5)
    cm.annotate_neutral(ax_bot, f"{pl_v[1]:.1f}%", (ex_v[1] + pl_v[1] * 0.5, y_b[1]), color=cm.C.ink, fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=5)
    cm.annotate_neutral(ax_bot, f"{nc_v[1]:.1f}%", (102.0, y_b[1]), color=cm.C.ink, fontsize=6.5, ha="left", va="center", zorder=5)

    ax_bot.set_yticks(y_b)
    ax_bot.set_yticklabels([r"$p_{\mathrm{halo}}=0$", r"$p_{\mathrm{halo}}=0.3$"], fontsize=7.0)
    ax_bot.tick_params(axis="y", length=0.0, pad=2.5)
    ax_bot.set_xlim(0.0, 116.0)
    ax_bot.set_xticks([0, 25, 50, 75, 100])
    ax_bot.set_ylim(-0.48, 1.52)
    ax_bot.set_xlabel(r"$n=100$ exact MILP share (%)", fontsize=7.4, labelpad=1.2)
    ax_bot.legend(loc="lower center", bbox_to_anchor=(0.47, 0.99), ncol=3, frameon=False, fontsize=6.6, handlelength=1.0, handletextpad=0.28, columnspacing=0.65)

    return cm.save_pdf(fig, out_dir, "fig02b_linear_penalty")


def build_fig02c(out_dir: Path) -> Path:
    cm.use(size=8.0)
    d01 = cm.load_json(SRC_LAGRANGIAN)
    regimes = d01["exp3_theorem3_dw_ablation"]["regimes"]
    nc_sg = d01["exp4_negative_controls"]["nc_a_dense_spinglass_dw"]

    reg_order = [
        ("nonadditive_potts", "Potts\n(non-add.)"),
        ("nc_dense_sg", "Dense mixed"),
        ("bilinear_high_halo", "High halo"),
        ("bilinear_dominicks_mix", "Dom. mix"),
        ("bilinear_pure_cannib", "Pure cannib."),
    ]
    methods = [
        ("subgrad_static", "Subgrad (static)", cm.C.slate, "o", cm.C.white, cm.C.slate, 0.85, 3.4),
        ("subgrad_adaptive", "Subgrad (adapt.)", cm.C.amber, "s", cm.C.white, cm.C.amber, 0.85, 3.4),
        ("bundle_iter_qpboi", "Bundle+I", cm.C.blue, "^", cm.C.blue, cm.C.white, 0.45, 4.0),
        ("bundle_iter_qpboi_tri", "Bundle+I+Tri", cm.C.green, "o", cm.C.green, cm.C.white, 0.45, 4.1),
    ]

    extracted = []
    for rk, rlbl in reg_order:
        rec = {"key": rk, "regime": rlbl, "methods": {}}
        if rk == "nc_dense_sg":
            assert int(nc_sg["total_errors"]) == 0
            rec["n_seeds"] = int(nc_sg["n_seeds"])
            rec["methods"]["bundle_iter_qpboi"] = nc_sg["bundle_fix_ratio"]
            rec["methods"]["bundle_iter_qpboi_tri"] = nc_sg["tri_fix_ratio"]
        else:
            rec["n_seeds"] = int(regimes[rk]["n_seeds"])
            for mk, *_ in methods:
                mv = regimes[rk]["methods"][mk]
                assert int(mv["total_errors"]) == 0
                rec["methods"][mk] = mv["fix_ratio"]
        extracted.append(rec)

    fig, ax = cm.figure_sub2(height_mm=PANEL_H)
    y_base = np.arange(len(reg_order), dtype=float)

    ax.axhspan(-0.50, 1.48, color=cm.C.faint, alpha=0.72, linewidth=0.0, zorder=0)
    ax.axhline(1.48, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)
    for sep in (0.50, 2.50, 3.50):
        ax.axhline(sep, color=cm.C.faint, linewidth=0.55, zorder=1)
    ax.axvline(100.0, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)
    ax.axvline(0.0, color=cm.C.faint, linewidth=0.70, zorder=0)

    dy_4 = [0.24, 0.08, -0.08, -0.24]
    dy_2 = [0.10, -0.10]

    for r_idx, rec in enumerate(extracted):
        avail = [(m_idx, m) for m_idx, m in enumerate(methods) if m[0] in rec["methods"]]
        offsets = dy_2 if len(avail) == 2 else dy_4
        for slot_i, (_, (mk, _mlbl, col, marker, mfc, mec, mew, ms)) in enumerate(avail):
            fr = rec["methods"][mk]
            n_seeds = int(rec["n_seeds"])
            mu = float(fr["mean"]) * 100.0
            se = (float(fr["std"]) / math.sqrt(n_seeds)) * 100.0
            mx = float(fr["max"]) * 100.0
            yi = y_base[r_idx] + offsets[slot_i]

            ax.errorbar(
                [mu], [yi], xerr=[[min(se, mu)], [min(se, 100.0 - mu)]],
                fmt=marker, color=col, markersize=ms, markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew,
                elinewidth=0.80, capsize=1.4, zorder=4 + (1 if mk == "bundle_iter_qpboi_tri" else 0),
            )
            if mx - mu > 8.0:
                ax.plot([mu, mx], [yi, yi], color=col, linestyle=":", linewidth=0.85, zorder=3)
                ax.scatter([mx], [yi], s=20, marker="D", facecolors=cm.C.white, edgecolors=col, linewidths=0.95, zorder=6)

    cm.annotate_neutral(ax, "Bilinear: 100% (48/48)", (42.0, 3.0), color=cm.C.ink, fontsize=6.7, ha="center", va="center")
    potts_tri = extracted[0]["methods"]["bundle_iter_qpboi_tri"]
    cm.annotate_neutral(ax, f"max {float(potts_tri['max']) * 100.0:.0f}%", (float(potts_tri["max"]) * 100.0, 0.04), color=cm.C.ink, fontsize=6.6, ha="center", va="bottom")
    cm.annotate_neutral(ax, f"{float(potts_tri['mean']) * 100.0:.1f}%", (float(potts_tri["mean"]) * 100.0, 0.04), color=cm.C.slate, fontsize=6.6, ha="center", va="bottom")

    ax.set_yticks(y_base)
    ax.set_yticklabels([lbl for _, lbl in reg_order], fontsize=6.9)
    ax.tick_params(axis="y", length=0.0, pad=2.6)
    ax.set_xlim(-4.0, 105.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.56, len(reg_order) - 0.45)
    ax.set_xlabel("DW fixing ratio (%)")

    handles = [
        Line2D([0], [0], color=col, ls="None", marker=mk, ms=ms, mfc=mfc, mec=mec, mew=mew, label=lbl)
        for _, lbl, col, mk, mfc, mec, mew, ms in methods
    ]
    handles.append(Line2D([0], [0], color=cm.C.ink, ls="None", marker="D", ms=3.8, mfc=cm.C.white, mec=cm.C.ink, mew=0.9, label="Max"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.43, 1.01), ncol=3, frameon=False, fontsize=6.4, handletextpad=0.22, columnspacing=0.45, labelspacing=0.18)

    return cm.save_pdf(fig, out_dir, "fig02c_dw5_dotinterval")


def build_fig02d(out_dir: Path) -> Path:
    cm.use(size=8.0)
    e3 = cm.load_json(SRC_FRONTIERS)["exp3_universal_preprocessor"]
    assert int(e3["mt_p_err_count"]) == 0 and int(e3["bqp_p_err_count"]) == 0

    mt_sum, bqp_sum = e3["mt_summary"], e3["bqp_summary"]
    mt_recs, bqp_recs = e3["mt_records"], e3["bqp_records"]

    row_specs = [
        ("BQP_dense_n80_d35_NC", "bqp", r"BQP $n=80,\,d=0.35$"),
        ("BQP_mod_n60_d25", "bqp", r"BQP $n=60,\,d=0.25$"),
        ("BQP_sparse_n60_d10", "bqp", r"BQP $n=60,\,d=0.10$"),
        ("BQP_sparse_n100_d08", "bqp", r"BQP $n=100,\,d=0.08$"),
        ("MT_sparse_M25_K4_m5", "mt", r"DW $K=4$, sparse"),
        ("MT_dense_M40_K8_m5", "mt", r"DW $K=8,\,m=5$"),
        ("MT_dense_M40_K8_m0", "mt", r"DW $K=8,\,m=0$"),
        ("MT_strongcs_M25_K4_m5_NC", "mt", r"DW $K=4$, strong"),
    ]

    rows = []
    for key, grp, lbl in row_specs:
        summary = mt_sum[key] if grp == "mt" else bqp_sum[key]
        recs = mt_recs if grp == "mt" else bqp_recs
        seeds = [float(r["speedup_total_vs_full"]) for r in recs if r["regime"] == key]
        rows.append({
            "key": key,
            "grp": grp,
            "label": lbl,
            "fix_pct": float(summary["fix_ratio"]["mean"]) * 100.0,
            "sp_mean": float(summary["speedup_total_vs_full"]["mean"]),
            "sp_max": float(summary["speedup_total_vs_full"]["max"]),
            "seeds": seeds,
        })

    fig, ax = cm.figure_sub2(height_mm=PANEL_H)
    y = np.arange(len(rows), dtype=float)

    ax.axhspan(-0.50, 2.48, color=cm.C.faint, alpha=0.85, linewidth=0.0, zorder=0)
    ax.axhline(3.5, color=cm.C.silver, linestyle=":", linewidth=0.75, zorder=1)
    ax.axvline(1.0, color=cm.C.black, linestyle="--", linewidth=0.85, zorder=2)

    for yi, r in zip(y, rows):
        if r["grp"] == "mt":
            col, mk = cm.C.blue, "s"
        elif r["fix_pct"] > 0.0:
            col, mk = cm.C.amber, "o"
        else:
            col, mk = cm.C.slate, "o"

        jitter = np.linspace(-0.15, 0.15, len(r["seeds"]))
        ax.scatter(r["seeds"], yi + jitter, s=11, color=col, alpha=0.40, linewidths=0.0, zorder=3)
        if r["sp_max"] > 1.2:
            ax.plot([r["sp_mean"], r["sp_max"]], [yi, yi], color=col, linewidth=0.75, alpha=0.55, zorder=4)
        ax.scatter([r["sp_mean"]], [yi], s=25, marker=mk, facecolor=col, edgecolor=cm.C.ink, linewidths=0.60, zorder=5)
        if r["sp_max"] > 1.2:
            ax.scatter([r["sp_max"]], [yi], s=22, marker="D", facecolors=cm.C.white, edgecolors=col, linewidths=0.95, zorder=6)

        cm.annotate_neutral(ax, f"{r['fix_pct']:.0f}%", (30.0, yi), color=cm.C.slate if r["fix_pct"] == 0.0 else cm.C.ink, fontsize=6.6, ha="right", va="center")

    cm.annotate_neutral(ax, "fix", (30.0, 7.62), color=cm.C.slate, fontsize=6.6, ha="right", va="bottom", style="italic")
    k8_m0 = rows[6]
    cm.annotate_neutral(ax, f"{k8_m0['sp_max']:.2f}×", (k8_m0["sp_max"], 6.0), xytext=(5.5, 0.0), color=cm.C.ink, fontsize=6.6, fontweight="bold", ha="left", va="center")
    cm.annotate_neutral(ax, "no net speedup\n" + r"($d \geq 0.10$)", (0.068, 0.50), color=cm.C.slate, fontsize=6.4, ha="left", va="center", style="italic", linespacing=1.12)

    ax.set_xscale("log")
    ax.set_xlim(0.055, 34.5)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1.0, 10.0]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10"]))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=6.6)
    ax.tick_params(axis="y", length=0.0, pad=2.4)
    ax.set_ylim(-0.58, 7.95)
    ax.set_xlabel("Speedup (full / total time)")

    handles = [
        Line2D([0], [0], marker="s", color="none", mfc=cm.C.blue, mec=cm.C.ink, mew=0.6, ms=4.0, label="DW mean"),
        Line2D([0], [0], marker="o", color="none", mfc=cm.C.amber, mec=cm.C.ink, mew=0.6, ms=4.0, label="BQP mean"),
        Line2D([0], [0], marker="D", color="none", mfc=cm.C.white, mec=cm.C.ink, mew=0.9, ms=3.8, label="Max"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3, frameon=False, fontsize=6.6, handlelength=0.85, handletextpad=0.30, columnspacing=0.62)

    return cm.save_pdf(fig, out_dir, "fig02d_highs_speedup")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure 2 (empirical halo, linear-penalty breakdown, DW-5, HiGHS speedup).")
    build_fig02a(out_dir)
    build_fig02b(out_dir)
    build_fig02c(out_dir)
    build_fig02d(out_dir)


if __name__ == "__main__":
    main()
