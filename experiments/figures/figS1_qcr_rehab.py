"""Figure S1: Dual-valid QCR (SDP+RR and Eigen-OA) vs HiGHS McCormick time-gap Pareto (Supp. S3).

Generates `figS1_qcr_rehab.pdf` (90.0 x 64.0 mm) in `experiments/figures/out/`.
Usage: python -I experiments/figures/figS1_qcr_rehab.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SRC_K8_RUNS = "polyhedral_crossover/k8_and_qcr_runs.jsonl"
PANEL_W = cm.COR_W1
PANEL_H = 64.0


def build_figS1(out_dir: Path) -> Path:
    cm.use(size=8.0)
    raw_rows = cm.load_jsonl(SRC_K8_RUNS)
    qcr_rows = [r for r in raw_rows if r.get("block") in ("qcr_track01", "qcr_track04")]

    assert len(qcr_rows) == 100
    n_viol = sum(1 for r in qcr_rows if bool(r["sdp_bound_violated"]))
    n_oa_broke1 = sum(1 for r in qcr_rows if bool(r["oa_broke_sdp_at_iter1"]))
    assert n_viol == 0 and n_oa_broke1 == 54

    dense_groups: dict[tuple[int, float], list[dict]] = defaultdict(list)
    sparse_groups: dict[int, list[dict]] = defaultdict(list)
    for r in qcr_rows:
        if r["block"] == "qcr_track01":
            dense_groups[(int(r["n"]), float(r["p_halo"]))].append(r)
        else:
            sparse_groups[int(r["n"])].append(r)

    def _agg(recs: list[dict], t_key: str, g_key: str) -> tuple[float, float, float, float]:
        ts = np.asarray([float(x[t_key]) for x in recs], dtype=float)
        gs = np.asarray([100.0 * float(x["safe_normalized_gaps"][g_key]) for x in recs], dtype=float)
        return float(ts.mean()), float(gs.mean()), float(gs.std(ddof=1) / np.sqrt(len(gs))), float(gs.min())

    fig, ax = cm.figure(width_mm=PANEL_W, height_mm=PANEL_H)
    ax.axhline(0.0, color=cm.C.faint, linewidth=0.8, zorder=0)

    for n_val in sorted(sparse_groups):
        recs = sparse_groups[n_val]
        t_hi, g_hi, _, _ = _agg(recs, "highs_wall_s", "HiGHS_McCormick_30s")
        t_rr, g_rr, se_rr, _ = _agg(recs, "qcr_t_rr", "QCR_SDP_RR")
        t_rr_sp = t_rr * (1.02 if n_val == 80 else 1.0)
        ax.plot([t_hi], [g_hi], marker="^", markersize=4.2, markerfacecolor=cm.C.white, markeredgecolor=cm.C.vermilion, markeredgewidth=0.95, linestyle="None", zorder=4)
        ax.errorbar([t_rr_sp], [g_rr], yerr=[min(g_rr, se_rr)], fmt="o", color=cm.C.purple, markersize=3.9, markerfacecolor=cm.C.white, markeredgecolor=cm.C.purple, markeredgewidth=0.95, elinewidth=0.7, capsize=1.4, zorder=5)

    dodge_rr = {(60, 0.0): 1.12, (60, 0.45): 1.00, (80, 0.0): 0.82, (80, 0.45): 0.91}
    dodge_oa = {(60, 0.0): 1.00, (60, 0.45): 1.00, (80, 0.0): 1.38, (80, 0.45): 1.21}

    hardest_qcr = None
    hardest_hi = None
    for cell_key in sorted(dense_groups):
        recs = dense_groups[cell_key]
        t_rr, g_rr, se_rr, _ = _agg(recs, "qcr_t_rr", "QCR_SDP_RR")
        t_oa, g_oa, se_oa, _ = _agg(recs, "qcr_total_wall_s", "QCR_EigenOA")
        t_hi, g_hi, se_hi, best_hi = _agg(recs, "highs_wall_s", "HiGHS_McCormick_30s")

        t_rr_p = t_rr * dodge_rr.get(cell_key, 1.0)
        t_oa_p = t_oa * dodge_oa.get(cell_key, 1.0)

        if cell_key[1] > 0.0:
            ax.plot([t_rr_p, t_hi], [g_rr, g_hi], color=cm.C.silver, linestyle=":", linewidth=0.85, zorder=2)

        ax.errorbar([t_rr_p], [g_rr], yerr=[[min(g_rr, se_rr)], [se_rr]], fmt="o", color=cm.C.purple, markersize=4.3, markerfacecolor=cm.C.purple, markeredgecolor=cm.C.white, markeredgewidth=0.45, elinewidth=0.85, capsize=1.5, zorder=6)
        ax.errorbar([t_oa_p], [g_oa], yerr=[[min(g_oa, se_oa)], [se_oa]], fmt="s", color=cm.C.amber, markersize=3.9, markerfacecolor=cm.C.amber, markeredgecolor=cm.C.white, markeredgewidth=0.45, elinewidth=0.8, capsize=1.5, zorder=5)
        ax.errorbar([t_hi], [g_hi], yerr=[[min(g_hi, se_hi)], [se_hi]], fmt="^", color=cm.C.vermilion, markersize=4.6, markerfacecolor=cm.C.vermilion, markeredgecolor=cm.C.white, markeredgewidth=0.45, elinewidth=0.9, capsize=1.6, zorder=6)
        if best_hi > 1.0:
            ax.scatter([t_hi], [best_hi], marker="D", s=18, facecolor=cm.C.white, edgecolor=cm.C.vermilion, linewidth=0.85, zorder=5)

        if cell_key == (80, 0.45):
            hardest_qcr = (t_rr_p, g_rr)
            hardest_hi = (t_hi, g_hi, best_hi)

    assert hardest_qcr is not None and hardest_hi is not None

    ax.text(hardest_hi[0] * 0.80, hardest_hi[1] + 0.8, f"{hardest_hi[1]:.1f}%", color=cm.C.vermilion, fontsize=7.3, ha="right", va="center")
    ax.text(hardest_hi[0] * 0.80, hardest_hi[2], f"min {hardest_hi[2]:.1f}%", color=cm.C.vermilion, fontsize=6.9, ha="right", va="center")
    ax.text(15.0, 4.6, f"{hardest_qcr[1]:.1f}%", color=cm.C.purple, fontsize=7.3, ha="right", va="center")
    ax.text(0.09, 3.8, "Sparse $d=0.15$\n(HiGHS 0%)", color=cm.C.slate, fontsize=6.9, linespacing=1.42, ha="left", va="bottom")
    ax.text(0.085, 15.2, f"{n_viol}/100 SDP viol.\n{n_oa_broke1}/100 OA cut > SDP", color=cm.C.ink, fontsize=6.9, linespacing=1.50, ha="left", va="bottom")

    handles = [
        Line2D([0], [0], color=cm.C.vermilion, ls="None", marker="^", ms=4.3, mfc=cm.C.vermilion, mec=cm.C.white, mew=0.4, label="HiGHS McC (dense)"),
        Line2D([0], [0], color=cm.C.purple, ls="None", marker="o", ms=4.1, mfc=cm.C.purple, mec=cm.C.white, mew=0.4, label="QCR (SDP+RR)"),
        Line2D([0], [0], color=cm.C.amber, ls="None", marker="s", ms=3.9, mfc=cm.C.amber, mec=cm.C.white, mew=0.4, label="QCR (Eigen-OA)"),
        Line2D([0], [0], color=cm.C.ink, ls="None", marker="D", ms=3.9, mfc=cm.C.white, mec=cm.C.vermilion, mew=0.85, label="Best seed (min)"),
        Line2D([0], [0], color=cm.C.slate, ls="None", marker="o", ms=3.9, mfc=cm.C.white, mec=cm.C.slate, mew=0.85, label="Hollow: sparse $d=0.15$"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6.8, handletextpad=0.3, labelspacing=0.25, borderaxespad=0.25)

    ax.set_xscale("log")
    ax.set_xlim(0.06, 55.0)
    ax.set_ylim(-2.6, 44.5)
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Wall-clock time (s)")
    ax.set_ylabel("Safe normalized gap (%)")

    return cm.save_pdf(fig, out_dir, "figS1_qcr_rehab")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure S1 (dual-valid QCR time-gap Pareto).")
    build_figS1(out_dir)


if __name__ == "__main__":
    main()
