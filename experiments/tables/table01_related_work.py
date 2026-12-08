"""Table 1: Structural positioning of this study against recent literature on multi-level
retail pricing, polyhedral/SDP BQP relaxations, exact variable persistence, and
Fix-and-Optimize matheuristics (Sec. 2), with automated verification of the key
empirical positioning metrics from data/runs/.

Usage:
    python -I experiments/tables/table01_related_work.py
    python -I experiments/tables/table01_related_work.py --latex
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_suite_json, load_suite_jsonl, parse_table_args

LITERATURE_ROWS = [
    ("Perez-Castillo & Lorente (2026)", "Y", "Sym.(a)", "--", "--", "--", "--", "KL / Louvain QUBO"),
    ("Zhu et al. (2026)", "Y", "--", "--", "Master(b)", "--", "Unary LP", "Segment Benders"),
    ("He et al. (2024); Wu et al. (2026)", "Y", "--", "--", "Y", "--", "Simplotope", "Pairwise LP / B&B"),
    ("Hu et al. (2026); Charbonneau (2026); Hou (2025)", "--", "Y", "--", "Y", "--", "SDP / RLT", "Global QCR / ALM"),
    ("Yang et al. (2026a, 2026b)", "--", "Y", "--", "Y", "--", "SDP-Benders", "CAF / Compact QUBO"),
    ("Ide (2025); Schuetz (2026); Wagner (2025)", "--", "Y", "--", "Partial", "Heur.", "--", "Sample / IP reduction"),
    ("Franca (2026); Amiri-Aref (2025); Llenas (2026)", "Y", "--", "Y", "Y", "--", "MILP", "Classical FO / MILP"),
    ("Cohen et al. (2021); Cadahia et al. (2026)", "--", "--", "Y", "Y", "--", "Exact LP", "Binary subst. pricing"),
    ("This paper", "Y", "Y", "Y", "Y", "Y", "LP+SDP+RLT", "1D/2D Exact-Bdry FO"),
]


def render_latex() -> str:
    return r"""\begin{table}[tbp]
\centering
\caption{Structural positioning of this study against recent literature on multi-level retail pricing, polyhedral/SDP BQP relaxations, exact variable persistence, and Fix-and-Optimize matheuristics.}
\label{tab:b1}
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabularx}{\textwidth}{@{} >{\raggedright\arraybackslash}p{4.3cm} c c c c c c >{\raggedright\arraybackslash}X @{}}
\toprule
\textbf{Study / Stream} & \shortstack{\textbf{Multi-}\\\textbf{level}} & \shortstack{\textbf{Signed}\\\textbf{halo}} & \shortstack{\textbf{Multi-}\\\textbf{period}} & \shortstack{\textbf{Global}\\\textbf{rules}} & \shortstack{\textbf{Exact}\\\textbf{persist.}} & \shortstack{\textbf{LP / SDP}\\\textbf{convex.}} & \textbf{Decomposition / Solver} \\
\midrule
\citet{perezcastillo_2026_crosselastic_pricing} & $\checkmark$ & Sym.\textsuperscript{a} & -- & -- & -- & -- & KL / Louvain QUBO \\
\citet{zhu_2026_logit_pricing} & $\checkmark$ & -- & -- & Master\textsuperscript{b} & -- & Unary LP & Segment Benders \\
\citet{he_2024_simplotope}; \citet{wu_2026_disjunctive_submod} & $\checkmark$ & -- & -- & $\checkmark$ & -- & Simplotope & Pairwise LP / B\&B \\
\citet{hu_2026_miqcr_fr,charbonneau_2026_boxcone_rlt,hou_2025_rinnal} & -- & $\checkmark$ & -- & $\checkmark$ & -- & SDP / RLT & Global QCR / ALM \\
\citet{yang_2026_cor_compact_qubo,yang_2026_caf} & -- & $\checkmark$ & -- & $\checkmark$ & -- & SDP--Benders & CAF / Compact QUBO \\
\citet{ide_2025_mpspvar,schuetz_2026_qredumis,wagner_2025_qubo_ip} & -- & $\checkmark$ & -- & Partial & Heur. & -- & Sample / IP reduction \\
\citet{franca_2026_cor_fo,amiriaref_2025_cor_fo,llenas_2026_pepsico} & $\checkmark$ & -- & $\checkmark$ & $\checkmark$ & -- & MILP & Classical FO / MILP \\
\citet{cohen_2021_multiitem,cadahia_2026_dominicks} & -- & -- & $\checkmark$ & $\checkmark$ & -- & Exact LP & Binary subst.\ pricing \\
\midrule
\textbf{This paper} & $\bm{\checkmark}$ & $\bm{\checkmark}$ & $\bm{\checkmark}$ & $\bm{\checkmark}$ & $\bm{\checkmark}$ & \textbf{LP+SDP+RLT} & \textbf{1D/2D Exact-Bdry FO} \\
\bottomrule
\end{tabularx}
\par\vspace{2pt}
\raggedright\scriptsize
\textsuperscript{a}Draws symmetric uniform cross-elasticities ($\pm 20\%$) in an unconstrained ($m=0$) one-hot QUBO.
\textsuperscript{b}Supports linear master constraints in a finite-mixture logit model; non-separable signed quadratic cross-SKU couplings break per-segment Benders separability.
\end{table}"""


def verify_positioning_metrics() -> dict[str, float]:
    pos = load_suite_json("empirical_pos", "pos_structure.json")["exp1_empirical_structure_audit"]
    mc = load_suite_json("empirical_pos", "multicat_and_zenodo.json")
    front = load_suite_json("polyhedral_crossover", "frontiers.json")
    rc = load_suite_json("polyhedral_crossover", "rank_crossover_and_rlt1.json")
    k8 = load_suite_json("polyhedral_crossover", "k8_and_qcr_summary.json")
    sp = load_suite_json("windowed_tournament", "spatiotemporal_and_external.json")
    ts = load_suite_json("summary", "track_summary.json")
    bqp_recs = load_suite_jsonl("persistence_audit", "binary_bqp_anytime.jsonl")

    cats = mc["part1_dominicks_multi_category_audit"]["categories"].values()
    f_halo_dom = [float(c[est]["structural"]["f_halo"]) for c in cats for est in ("dense_ols", "sparse_omp")]
    f_halo_min = min(f_halo_dom)
    f_halo_max = max(f_halo_dom)
    f_halo_uci = float(pos["datasets"]["uci_online_retail_basket"]["structural"]["f_halo"])

    ma500 = k8["zenodo_perez2026"]["MA_500_full"]
    ratio_ls = float(ma500["Windowed_CT_heff_HiGHS"]["profit"]["mean"]) / float(
        ma500["published"]["MA_500_LS_H"]["pub_global_profit"]
    )
    ratio_kl = float(ma500["Windowed_CT_heff_HiGHS"]["profit"]["mean"]) / float(
        ma500["published"]["MA_500_KL_H"]["pub_global_profit"]
    )

    c19_m5 = sp["exp19c_constrained_zenodo_cor2026"]["benchmarks"]["MA_500_m5"]
    ed_kl = float(c19_m5["competitor_cluster_edgedrop"]["KL_16cl"]["global_profit"])
    ed_ls = float(c19_m5["competitor_cluster_edgedrop"]["LS_21cl"]["global_profit"])
    fo_m5 = float(c19_m5["solvers"]["CT_FO_HiGHS"]["final_profit"])
    n20_m5 = float(c19_m5["solvers"]["CT_AL_Noisy20_SA"]["final_profit"])
    gain_min = 100.0 * (min(fo_m5, n20_m5) - ed_ls) / ed_ls
    gain_max = 100.0 * (max(fo_m5, n20_m5) - ed_kl) / ed_kl

    c10_map = {float(row[0]): 100.0 * float(row[2]) for row in ts["durham_c10"]}
    c100 = k8["dataset_audit_patches"]["durham_c100"]
    c100_p0 = 100.0 * float(c100["p_halo_0.00"]["exists_frac_all"])
    c100_p30 = 100.0 * float(c100["p_halo_0.30"]["exists_frac_all"])

    gaps_m60_k8 = []
    for rec in bqp_recs:
        if rec.get("sub") == "track02" and rec.get("kind") == "dominicks" and rec.get("M") == 60 and rec.get("K") == 8:
            best_p = max(
                v
                for sv in rec["res"].values()
                if isinstance(sv, dict) and "curve" in sv
                for v in sv["curve"].values()
                if v is not None
            )
            p10 = rec["res"]["HiGHS_Stair"]["curve"]["10.0"]
            gaps_m60_k8.append(100.0 * (best_p - p10) / best_p)
    assert len(gaps_m60_k8) == 10
    gap10_mean = sum(gaps_m60_k8) / len(gaps_m60_k8)

    r_star_m0 = float(rc["exp_17c_polyhedral_rank_crossover"]["summary_by_m"]["m0"]["r_star_continuous"])
    r_star_m5 = float(rc["exp_17c_polyhedral_rank_crossover"]["summary_by_m"]["m5"]["r_star_continuous"])
    max_speedup = float(
        front["exp3_universal_preprocessor"]["mt_summary"]["MT_dense_M40_K8_m0"]["speedup_total_vs_full"]["max"]
    )
    rlt1_comp = float(
        [r for r in rc["exp_17d_temporal_rlt1_phase"]["complexity_scaling_table"] if r["M"] == 100 and r["T"] == 12][0][
            "pair_compression_same_level_x"
        ]
    )

    assert round(f_halo_min, 4) == 0.3704 and round(f_halo_max, 4) == 0.5531
    assert round(f_halo_uci, 4) == 0.9648
    assert round(ratio_ls, 4) == 1.982 and round(ratio_kl, 4) == 2.0756
    assert round(gain_min, 2) == 76.03 and round(gain_max, 2) == 83.33
    assert round(c10_map[0.0], 2) == 100.0 and round(c10_map[0.3], 2) == 75.6
    assert round(c100_p0, 2) == 82.5 and round(c100_p30, 2) == 36.0
    assert round(gap10_mean, 2) == 14.22
    assert round(r_star_m0, 4) == 2.8428 and round(r_star_m5, 4) == 2.3599
    assert round(max_speedup, 2) == 6.48
    assert round(rlt1_comp, 2) == 131.67

    return {
        "f_halo_min": f_halo_min,
        "f_halo_max": f_halo_max,
        "f_halo_uci": f_halo_uci,
        "ratio_ls": ratio_ls,
        "ratio_kl": ratio_kl,
        "r_star_m0": r_star_m0,
        "r_star_m5": r_star_m5,
        "max_speedup": max_speedup,
        "rlt1_comp": rlt1_comp,
    }


def main() -> None:
    args = parse_table_args("Table 1: Related-work structural positioning matrix (Sec. 2).")
    stats = verify_positioning_metrics()

    if args.latex:
        print(render_latex())
        return

    header = (
        f"{'Study / Stream':<48}  {'ML':>2}  {'Halo':>7}  {'MP':>2}  "
        f"{'Rules':>9}  {'Pers.':>5}  {'Convex.':>11}  {'Decomposition / Solver'}"
    )
    print(header)
    print("-" * (len(header) + 6))
    for idx, row in enumerate(LITERATURE_ROWS):
        if idx == len(LITERATURE_ROWS) - 1:
            print("-" * (len(header) + 6))
        study, ml, halo, mp, rules, pers, conv, decomp = row
        print(
            f"{study:<48}  {ml:>2}  {halo:>7}  {mp:>2}  "
            f"{rules:>9}  {pers:>5}  {conv:>11}  {decomp}"
        )
    print(
        f"\nVerified empirical positioning scalars: f_halo in [{stats['f_halo_min']:.4f}, {stats['f_halo_uci']:.4f}] "
        f"(Dominick's [{stats['f_halo_min']:.4f}, {stats['f_halo_max']:.4f}]), "
        f"MA_500 ratio {stats['ratio_ls']:.3f}x-{stats['ratio_kl']:.3f}x, "
        f"r*={stats['r_star_m0']:.2f}/{stats['r_star_m5']:.2f}, "
        f"max HiGHS speedup {stats['max_speedup']:.2f}x, RLT-1 compression {stats['rlt1_comp']:.2f}x."
    )


if __name__ == "__main__":
    main()
