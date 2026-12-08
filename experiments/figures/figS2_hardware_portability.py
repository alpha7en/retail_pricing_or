"""Figure S2: Hardware-portability diagnostics under software simulation (Supp. S5).

Generates 2 standalone vector PDFs in `experiments/figures/out/`:
  - `figS2a_hardware_compactness.pdf` (90.0 x 60.0 mm, Pegasus P16 & Zephyr Z15 footprints)
  - `figS2b_pcl_oh_collapse.pdf`      (90.0 x 62.0 mm, L=20 finite-precision PCL-OH breakdown)

Usage: python -I experiments/figures/figS2_hardware_portability.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm

SRC_JOINT = "multiperiod_rlt1/joint_model.json"
SRC_SINGLE = "windowed_tournament/single_period_windows.json"
SRC_SPATIO = "windowed_tournament/spatiotemporal_and_external.json"
SRC_K8_SUM = "polyhedral_crossover/k8_and_qcr_summary.json"


def build_figS2a(out_dir: Path) -> Path:
    cm.use(size=8.0)
    d07 = cm.load_json(SRC_JOINT)["exp4_minorminer"]["cases"]
    d11 = cm.load_json(SRC_SINGLE)["exp5_minorminer_and_dr"]["minorminer"]["graphs"]
    d19 = cm.load_json(SRC_SPATIO)["exp19a_2d_spatiotemporal"]["minorminer_2d_windows"]
    cm.assert_dr_and_perr(d19, "figS2a")

    rows = [
        ("T=4 Core", d07["T4_dominicks_M8"]["DW+QPBO-P_core"]["P16"]["phys_qubits_mean"],
         d07["T4_dominicks_M8"]["DW+QPBO-P_core"]["Z15"]["phys_qubits_mean"],
         d07["T4_dominicks_M8"]["DW+QPBO-P_core"]["P16"]["max_chain_mean"],
         d07["T4_dominicks_M8"]["DW+QPBO-P_core"]["Z15"]["max_chain_mean"]),
        ("T=8 Core", d07["T8_synth_M6_halo43"]["DW+QPBO-P_core"]["P16"]["phys_qubits_mean"],
         d07["T8_synth_M6_halo43"]["DW+QPBO-P_core"]["Z15"]["phys_qubits_mean"],
         d07["T8_synth_M6_halo43"]["DW+QPBO-P_core"]["P16"]["max_chain_mean"],
         d07["T8_synth_M6_halo43"]["DW+QPBO-P_core"]["Z15"]["max_chain_mean"]),
        ("1D Win W=8", d11["win_hybrid_W8"]["topologies"]["Pegasus_P16"]["physical_qubits_mean"],
         d11["win_hybrid_W8"]["topologies"]["Zephyr_Z15"]["physical_qubits_mean"],
         d11["win_hybrid_W8"]["topologies"]["Pegasus_P16"]["max_chain_mean"],
         d11["win_hybrid_W8"]["topologies"]["Zephyr_Z15"]["max_chain_mean"]),
        ("2D Win 24q", d19["hard_potts_60x8_2d_win24q"]["base_2d_window"]["topologies"]["P16"]["phys_qubits_mean"],
         d19["hard_potts_60x8_2d_win24q"]["base_2d_window"]["topologies"]["Z15"]["phys_qubits_mean"],
         d19["hard_potts_60x8_2d_win24q"]["base_2d_window"]["topologies"]["P16"]["max_chain_mean"],
         d19["hard_potts_60x8_2d_win24q"]["base_2d_window"]["topologies"]["Z15"]["max_chain_mean"]),
        ("T=4 DW Full", d07["T4_dominicks_M8"]["DW_full_AL"]["P16"]["phys_qubits_mean"],
         d07["T4_dominicks_M8"]["DW_full_AL"]["Z15"]["phys_qubits_mean"],
         d07["T4_dominicks_M8"]["DW_full_AL"]["P16"]["max_chain_mean"],
         d07["T4_dominicks_M8"]["DW_full_AL"]["Z15"]["max_chain_mean"]),
        ("T=8 DW Full", d07["T8_synth_M6_halo43"]["DW_full_AL"]["P16"]["phys_qubits_mean"],
         d07["T8_synth_M6_halo43"]["DW_full_AL"]["Z15"]["phys_qubits_mean"],
         d07["T8_synth_M6_halo43"]["DW_full_AL"]["P16"]["max_chain_mean"],
         d07["T8_synth_M6_halo43"]["DW_full_AL"]["Z15"]["max_chain_mean"]),
        ("Global M=60", d11["global_M60_DW_lag"]["topologies"]["Pegasus_P16"]["physical_qubits_mean"],
         d11["global_M60_DW_lag"]["topologies"]["Zephyr_Z15"]["physical_qubits_mean"],
         d11["global_M60_DW_lag"]["topologies"]["Pegasus_P16"]["max_chain_mean"],
         d11["global_M60_DW_lag"]["topologies"]["Zephyr_Z15"]["max_chain_mean"]),
    ]

    comp_t4 = rows[4][1] / rows[0][1]
    comp_t8 = rows[5][1] / rows[1][1]
    comp_1d = rows[6][1] / rows[2][1]

    fig, ax = cm.figure(width_mm=cm.COR_W1, height_mm=60.0)
    ys = np.arange(len(rows), dtype=float)
    bh = 0.34
    p16_vals = [float(r[1]) for r in rows]
    z15_vals = [float(r[2]) for r in rows]

    ax.axhline(3.5, color=cm.C.silver, linestyle="--", linewidth=0.65, zorder=1)
    ax.barh(ys + 0.5 * bh, p16_vals, height=bh, facecolor=cm.C.blue, edgecolor=cm.C.blue, linewidth=0.55, label="Pegasus P16", zorder=3)
    ax.barh(ys - 0.5 * bh, z15_vals, height=bh, facecolor=cm.C.white, edgecolor=cm.C.green, hatch="////", linewidth=0.8, label="Zephyr Z15", zorder=3)

    for i, (_lbl, pq_p, pq_z, mc_p, mc_z) in enumerate(rows):
        x_pos = max(pq_p, pq_z) * 1.18
        if i == 0:
            tag = f"mc {mc_p:.2f} ({comp_t4:.1f}×)"
        elif i == 1:
            tag = f"mc {mc_p:.1f} ({comp_t8:.1f}×)"
        elif i == 2:
            tag = f"mc {mc_p:.1f} ({comp_1d:.1f}×)"
        elif i == 3:
            tag = f"mc {mc_z:.2f}–{mc_p:.2f}"
        else:
            tag = f"mc {mc_p:.0f}" if mc_p >= 10 else f"mc {mc_p:.1f}"
        ax.text(x_pos, i, tag, color=cm.C.blue if i <= 3 else cm.C.slate, fontsize=7.0, ha="left", va="center")

    ax.set_xscale("log")
    ax.set_xlim(5.0, 22000.0)
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000]))
    ax.xaxis.set_major_formatter(FixedFormatter([r"$10^{1}$", r"$10^{2}$", r"$10^{3}$", r"$10^{4}$"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Physical qubits (log scale)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 0.01), frameon=False, fontsize=7.2, handlelength=1.25, handletextpad=0.35, labelspacing=0.25)

    return cm.save_pdf(fig, out_dir, "figS2a_hardware_compactness")


def build_figS2b(out_dir: Path) -> Path:
    cm.use(size=8.0)
    sm = cm.load_json(SRC_K8_SUM)["zenodo_perez2026"]["small_instances"]
    cm.assert_dr_and_perr(sm, "figS2b")

    insts = ["CT_10", "SA_50", "MA_500_slice50"]
    inst_labels = ["CT10\n(M=10)", "SA50\n(M=50)", "MA500\n(slice 50)"]
    methods = [
        ("PCL_OH_hardcoded", "PCL-OH (5000)", cm.C.vermilion, cm.C.white, "////"),
        ("OH_persku_nf", "OH-NF", cm.C.amber, cm.C.white, "\\\\\\"),
        ("DW_persku_nf", "DW-NF", cm.C.ink, cm.C.green, "///"),
        ("2spin_surj", "2-spin / Surj.", cm.C.blue, cm.C.blue, ""),
    ]

    fig, ax = cm.figure(width_mm=cm.COR_W1, height_mm=62.0)
    x = np.arange(len(insts), dtype=float)
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    ax.axhline(0.0, color=cm.C.silver, linestyle="-", linewidth=0.65, zorder=1)
    for (mkey, mlabel, ec, fc, hatch), dx in zip(methods, offsets):
        means = [float(sm[inst]["encodings_L20_n20_summary"][mkey]["noisy_ratio_mean"]) for inst in insts]
        sds = [float(sm[inst]["encodings_L20_n20_summary"][mkey]["noisy_ratio_std"]) for inst in insts]
        bests = [float(sm[inst]["encodings_L20_n20_summary"][mkey]["noisy_ratio_best"]) for inst in insts]
        yerr_lo = [min(m, s) for m, s in zip(means, sds)]
        yerr_hi = [min(1.01 - m, s) for m, s in zip(means, sds)]

        ax.bar(x + dx, means, width=w, facecolor=fc, edgecolor=ec, hatch=hatch, linewidth=0.7, label=mlabel, zorder=3)
        ax.errorbar(x + dx, means, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor=cm.C.ink, elinewidth=0.8, capsize=1.5, zorder=4)
        ax.scatter(x + dx, bests, marker="D", s=11, facecolor=cm.C.white, edgecolor=cm.C.ink, linewidth=0.7, zorder=5)

    ax.text(2.0 - 1.5 * w, 0.055, "0.00", color=cm.C.vermilion, fontsize=7.1, ha="center", va="bottom")
    ax.text(
        2.0 + 1.5 * w,
        1.03,
        f"{float(sm['MA_500_slice50']['encodings_L20_n20_summary']['2spin_surj']['noisy_ratio_mean']):.2f}",
        color=cm.C.blue,
        fontsize=7.2,
        ha="center",
        va="bottom",
    )
    ax.axhline(1.0, color=cm.C.silver, linestyle=":", linewidth=0.7, zorder=1)

    handles = [
        Patch(facecolor=cm.C.white, edgecolor=cm.C.vermilion, hatch="////", lw=0.8, label="PCL-OH"),
        Patch(facecolor=cm.C.white, edgecolor=cm.C.amber, hatch="\\\\\\", lw=0.8, label="OH-NF"),
        Patch(facecolor=cm.C.green, edgecolor=cm.C.ink, hatch="///", lw=0.65, label="DW-NF"),
        Patch(facecolor=cm.C.blue, edgecolor=cm.C.blue, lw=0.6, label="2-spin/Surj."),
        Line2D([0], [0], color="none", marker="D", ms=3.5, mfc=cm.C.white, mec=cm.C.ink, mew=0.75, label="Best"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.00, 1.02), ncol=2, frameon=False, fontsize=6.9, handlelength=1.15, handletextpad=0.3, columnspacing=0.55, labelspacing=0.22)

    ax.set_xticks(x)
    ax.set_xticklabels(inst_labels)
    ax.set_xlim(-0.52, 2.55)
    ax.set_ylim(-0.04, 1.32)
    ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax.set_ylabel(r"Profit ratio ($L\!=\!20$)")

    return cm.save_pdf(fig, out_dir, "figS2b_pcl_oh_collapse")


def main() -> None:
    out_dir = cm.parse_out_dir("Generate Figure S2 (hardware compactness & L=20 PCL-OH breakdown).")
    build_figS2a(out_dir)
    build_figS2b(out_dir)


if __name__ == "__main__":
    main()
