"""Table 5: Direct head-to-head benchmark on the open cross-elastic pricing instances of
Perez-Castillo & Lorente (2026) (CT_10, SA_50, MA_500; unconstrained m=0 and constrained
m in {1,3,5}; Sec. 7.1).

Usage:
    python -I experiments/tables/table05_external_benchmark.py
    python -I experiments/tables/table05_external_benchmark.py --latex
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    assert_dr_q20_tree,
    fmt_k,
    fmt_k_pm_tex,
    fmt_num,
    fmt_p_math,
    fmt_p_plain,
    load_suite_json,
    parse_table_args,
)


def render_latex(
    ct10: dict[str, Any],
    sa50: dict[str, Any],
    ma500: dict[str, Any],
    b19c: dict[str, Any],
    w_ma500: dict[str, Any],
) -> str:
    ct10_pub = float(ct10["published"]["CT_10_sol"]["pub_global_profit"])
    ct10_fo = float(ct10["solvers"]["Windowed_CT_heff_HiGHS"]["profit"])
    ct10_n20 = float(ct10["solvers"]["Windowed_CT_heff_Noisy20SA"]["profit"])
    ct10_dsa = float(ct10["solvers"]["Discrete_SA"]["profit"])

    sa50_pub_h = float(sa50["published"]["SA_50_HYBRID"]["pub_global_profit"])
    sa50_pub_q = float(sa50["published"]["SA_50_QUANTUM"]["pub_global_profit"])
    sa50_ed_kl = float(sa50["edge_drop_ceilings"]["KL_max25"]["true_global_profit"])
    sa50_ed_sp = float(sa50["edge_drop_ceilings"]["Spectral_max25"]["true_global_profit"])
    sa50_fo = float(sa50["solvers"]["Windowed_CT_heff_HiGHS"]["profit"])
    sa50_n20 = float(sa50["solvers"]["Windowed_CT_heff_Noisy20SA"]["profit"])
    sa50_dsa = float(sa50["solvers"]["Discrete_SA"]["profit"])

    ma500_kl_h = float(ma500["published"]["MA_500_KL_H"]["pub_global_profit"])
    ma500_ls_h = float(ma500["published"]["MA_500_LS_H"]["pub_global_profit"])
    ma500_ed_kl = float(ma500["edge_drop_ceilings"]["published_KL_16clusters"]["true_global_profit"])
    ma500_ed_ls = float(ma500["edge_drop_ceilings"]["published_LS_21clusters"]["true_global_profit"])
    ma500_fo_m = float(ma500["Windowed_CT_heff_HiGHS"]["profit"]["mean"])
    ma500_fo_s = float(ma500["Windowed_CT_heff_HiGHS"]["profit"]["std"])
    ma500_fo_b = float(ma500["Windowed_CT_heff_HiGHS"]["best_profit"])
    ma500_n20_m = float(ma500["Windowed_CT_heff_Noisy20SA"]["profit"]["mean"])
    ma500_n20_s = float(ma500["Windowed_CT_heff_Noisy20SA"]["profit"]["std"])
    ma500_n20_b = float(ma500["Windowed_CT_heff_Noisy20SA"]["best_profit"])
    ma500_dsa_m = float(ma500["Discrete_SA"]["profit"]["mean"])
    ma500_dsa_s = float(ma500["Discrete_SA"]["profit"]["std"])
    ma500_dsa_b = float(ma500["Discrete_SA"]["best_profit"])
    ma500_dsa_t = float(ma500["Discrete_SA"]["time_s"]["mean"])
    ratio_ls = ma500_fo_m / ma500_ls_h
    ratio_kl = ma500_fo_m / ma500_kl_h

    def c19_row(key: str, label: str, is_k: bool = True) -> str:
        bv = b19c[key]
        t_budget = int(round(max(bv["checkpoints_s"])))
        ed_vals = [float(v["global_profit"]) for v in bv["competitor_cluster_edgedrop"].values()]
        sols = bv["solvers"]
        fo = float(sols["CT_FO_HiGHS"]["final_profit"])
        n20 = float(sols["CT_AL_Noisy20_SA"]["final_profit"])
        tabu = float(sols["Global_Tabu"]["final_profit"])
        dsa = float(sols["Discrete_SA_PR"]["final_profit"])
        g_low = 100.0 * (min(fo, n20) - max(ed_vals)) / max(ed_vals)
        g_high = 100.0 * (max(fo, n20) - min(ed_vals)) / min(ed_vals)
        same_ed = abs(max(ed_vals) - min(ed_vals)) < 1e-6
        same_gain = abs(g_high - g_low) < 0.05
        if is_k:
            ed_s = fmt_k(min(ed_vals)) if same_ed else f"{fmt_k(min(ed_vals))}/{fmt_k(max(ed_vals))}"
            fo_s, n20_s = fmt_k(fo), fmt_k(n20)
            tb_s = f"\\textbf{{{fmt_k(tabu)}}}" if tabu >= dsa else fmt_k(tabu)
            ds_s = f"\\textbf{{{fmt_k(dsa)}}}" if dsa > tabu else fmt_k(dsa)
        else:
            ed_s = fmt_num(min(ed_vals), 0) if same_ed else f"{fmt_num(min(ed_vals), 0)}/{fmt_num(max(ed_vals), 0)}"
            fo_s, n20_s = fmt_num(fo, 0), fmt_num(n20, 0)
            tb_s = f"\\textbf{{{fmt_num(tabu, 0)}}}" if tabu >= dsa else fmt_num(tabu, 0)
            ds_s = f"\\textbf{{{fmt_num(dsa, 0)}}}" if dsa > tabu else fmt_num(dsa, 0)
        gain_s = (
            f"$+{g_low:.1f}\\%$ vs.\\ ED"
            if same_gain
            else f"$+{g_low:.1f}\\%\\text{{--}}{{+}}{g_high:.1f}\\%$ vs.\\ ED"
        )
        return rf"{label}; ${t_budget}$s) & --- & {ed_s} & {fo_s} & {n20_s} & {tb_s} & {ds_s} & {gain_s} \\"

    c19_rows_tex = "\n".join([
        c19_row("SA_50_m5", r"\texttt{SA\_50} ($50,5$", is_k=False),
        c19_row("MA_500_m1", r"\texttt{MA\_500} ($500,1$", is_k=True),
        c19_row("MA_500_m3", r"\texttt{MA\_500} ($500,3$", is_k=True),
        c19_row("MA_500_m5", r"\texttt{MA\_500} ($500,5$", is_k=True),
    ])

    return rf"""\begin{{table}}[tbp]
\centering
\caption{{Direct head-to-head benchmark on the open cross-elastic pricing instances of \citet{{perezcastillo_2026_crosselastic_pricing}} (\texttt{{CT\_10}}, \texttt{{SA\_50}}, \texttt{{MA\_500}}; unconstrained $m=0$ and constrained $m \in \{{1,3,5\}}$). Bounded windows cap active subproblems at $\le 9$ (\texttt{{CT\_10}}), $\le 15$ (\texttt{{SA\_50}}), and $\le 30$ (\texttt{{MA\_500}}) binary DW variables ($\DRq \le 20$); \texttt{{MA\_500}} ($m=0, n=10$) reports single-line $\text{{mean}}\pm\text{{SD}}$ on a single CPU thread.}}
\label{{tab:b5}}
\scriptsize
\setlength{{\tabcolsep}}{{0.9pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c c l @{{}}}}
\toprule
\textbf{{Instance ($M, m; t$)}} & \shortstack{{\textbf{{P--C \& L}}\\[-1pt]\textbf{{(2026)}}}} & \shortstack{{\textbf{{Edge-Drop}}\\[-1pt]\textbf{{Ceiling}}}} & \shortstack{{\textbf{{Win.\ CT}}\\[-1pt]\textbf{{FO-HiGHS}}}} & \shortstack{{\textbf{{Win.\ CT}}\\[-1pt]\textbf{{AL-N20}}}} & \shortstack{{\textbf{{Global}}\\[-1pt]\textbf{{Tabu}}}} & \shortstack{{\textbf{{Discrete}}\\[-1pt]\textbf{{SA}}}} & \shortstack[l]{{\textbf{{Window Gain}}\\[-1pt]\textbf{{/ Note}}}} \\
\midrule
\texttt{{CT\_10}} ($10, 0$) & ${fmt_num(ct10_pub, 1)}$ & ${fmt_num(ct10_pub, 1)}$ & $\bm{{{fmt_num(ct10_fo, 1)}}}$ & $\bm{{{fmt_num(ct10_n20, 1)}}}$ & --- & $\bm{{{fmt_num(ct10_dsa, 1)}}}$ & $+{100.0 * (ct10_fo - ct10_pub) / ct10_pub:.1f}\%$ (opt.) \\
\texttt{{SA\_50}} ($50, 0$) & ${fmt_num(sa50_pub_h, 1)}/{fmt_num(sa50_pub_q, 1)}$\textsuperscript{{a}} & ${fmt_num(sa50_ed_kl, 0)}/{fmt_num(sa50_ed_sp, 0)}$ & $\bm{{{fmt_num(sa50_fo, 1)}}}$ & ${fmt_num(sa50_n20, 1)}$ & --- & $\bm{{{fmt_num(sa50_dsa, 1)}}}$ & $+{100.0 * (sa50_fo - sa50_pub_h) / sa50_pub_h:.2f}\%$ Hyb. \\
\texttt{{MA\_500}} ($500, 0$) & {fmt_k(ma500_kl_h)}/{fmt_k(ma500_ls_h)}\textsuperscript{{a}} & {fmt_k(ma500_ed_kl)}/{fmt_k(ma500_ed_ls)} & {fmt_k_pm_tex(ma500_fo_m, ma500_fo_s)} & {fmt_k_pm_tex(ma500_n20_m, ma500_n20_s)} & --- & {fmt_k_pm_tex(ma500_dsa_m, ma500_dsa_s, bold=True)} & $\bm{{{ratio_ls:.3f}\text{{--}}{ratio_kl:.3f}\times}}$\textsuperscript{{b}} \\
\midrule
{c19_rows_tex}
\bottomrule
\end{{tabular*}}
\par\vspace{{2pt}}
\raggedright\scriptsize
\textsuperscript{{a}}Published pairs list Hybrid/Quantum (\texttt{{SA\_50}}) and \texttt{{KL\_H}}/\texttt{{LS\_H}} (\texttt{{MA\_500}}); quantum solutions (\texttt{{SA\_50\_QUANTUM}}, \texttt{{MA\_500\_KL\_Q}}, \texttt{{MA\_500\_LS\_Q}}) violate one-hot constraints on $11$, $48$, and $32$ SKUs, respectively. On \texttt{{CT\_10}}, clustering drops $51.4\%$ of cross-SKU edges; on \texttt{{MA\_500}} ($m \in \{{1,3,5\}}$), monolithic \texttt{{HiGHS\_Stair}} builds $1{{,}}382{{,}}820$ columns and finds $0\%$ feasible solutions within the single-thread budget.
\textsuperscript{{b}}On \texttt{{MA\_500}} ($m=0, n=10$), \texttt{{Win.\ CT FO-HiGHS}} (best {fmt_k(ma500_fo_b)}) attains ${ratio_ls:.3f}\times$ vs.\ \texttt{{LS\_H}} and ${ratio_kl:.3f}\times$ vs.\ \texttt{{KL\_H}}, outperforming \texttt{{Win.\ CT AL-N20}} (best {fmt_k(ma500_n20_b)}, $10/0/0$, $\pHolm={fmt_p_math(w_ma500['MA500:WinCT_HiGHS_vs_WinCT_Noisy20SA']['p_holm'])}$), while \texttt{{Discrete-SA}} (best {fmt_k(ma500_dsa_b)}, ${ma500_dsa_t:.2f}\text{{ s}}$) edges \texttt{{Win.\ CT FO-HiGHS}} ($8/0/2$, $\pHolm={fmt_p_math(w_ma500['MA500:Discrete_SA_vs_WinCT_HiGHS']['p_holm'])}$).
\end{{table}}"""


def main() -> None:
    args = parse_table_args("Table 5: External benchmark vs. Perez-Castillo & Lorente (2026) (Sec. 7.1).")
    k8_sum = load_suite_json("polyhedral_crossover", "k8_and_qcr_summary.json")
    sp = load_suite_json("windowed_tournament", "spatiotemporal_and_external.json")
    ts = load_suite_json("summary", "track_summary.json")

    assert_dr_q20_tree(k8_sum, "k8_and_qcr_summary")
    assert_dr_q20_tree(sp, "spatiotemporal_and_external")

    hw = k8_sum["qcr_and_highs_wall"]["highs_wall_30s"]["by_M_K"]
    assert all(float(v["HiGHS_Stair_opt_30s_frac"]) == 1.0 for v in hw.values())

    sm_z = k8_sum["zenodo_perez2026"]["small_instances"]
    ct10 = sm_z["CT_10"]
    sa50 = sm_z["SA_50"]
    ma500 = k8_sum["zenodo_perez2026"]["MA_500_full"]
    w_ma500 = ts["recomputed_wilcoxon_holm"]["k8_ma500_qcr"]
    b19c = sp["exp19c_constrained_zenodo_cor2026"]["benchmarks"]

    ma500_kl_h = float(ma500["published"]["MA_500_KL_H"]["pub_global_profit"])
    ma500_ls_h = float(ma500["published"]["MA_500_LS_H"]["pub_global_profit"])
    ma500_fo_m = float(ma500["Windowed_CT_heff_HiGHS"]["profit"]["mean"])
    ma500_fo_b = float(ma500["Windowed_CT_heff_HiGHS"]["best_profit"])
    ma500_n20_m = float(ma500["Windowed_CT_heff_Noisy20SA"]["profit"]["mean"])
    ma500_dsa_m = float(ma500["Discrete_SA"]["profit"]["mean"])
    ma500_dsa_t = float(ma500["Discrete_SA"]["time_s"]["mean"])

    assert round(ma500_kl_h, 2) == 386755.74 and round(ma500_ls_h, 2) == 405006.75
    assert round(ma500_fo_m, 2) == 802732.18 and round(ma500_fo_b, 2) == 803011.0
    assert round(ma500_n20_m, 2) == 799595.29 and round(ma500_dsa_m, 2) == 803122.69
    assert round(ma500_dsa_t, 2) == 0.43
    assert round(ma500_fo_m / ma500_ls_h, 3) == 1.982 and round(ma500_fo_m / ma500_kl_h, 3) == 2.076

    def_m1 = 100.0 * (
        float(b19c["MA_500_m1"]["solvers"]["CT_FO_HiGHS"]["final_profit"])
        - float(b19c["MA_500_m1"]["solvers"]["Global_Tabu"]["final_profit"])
    ) / float(b19c["MA_500_m1"]["solvers"]["Global_Tabu"]["final_profit"])
    def_m3 = 100.0 * (
        float(b19c["MA_500_m3"]["solvers"]["CT_FO_HiGHS"]["final_profit"])
        - float(b19c["MA_500_m3"]["solvers"]["Global_Tabu"]["final_profit"])
    ) / float(b19c["MA_500_m3"]["solvers"]["Global_Tabu"]["final_profit"])
    assert round(def_m1, 2) == -24.11 and round(def_m3, 2) == -24.99
    assert round(float(b19c["MA_500_m5"]["solvers"]["CT_FO_HiGHS"]["final_profit"]), 2) == 574345.71
    assert round(float(b19c["MA_500_m5"]["solvers"]["CT_AL_Noisy20_SA"]["final_profit"]), 2) == 576402.44
    assert round(float(b19c["MA_500_m5"]["solvers"]["Global_Tabu"]["final_profit"]), 2) == 652636.03
    assert round(float(b19c["MA_500_m5"]["solvers"]["Discrete_SA_PR"]["final_profit"]), 2) == 643167.69

    if args.latex:
        print(render_latex(ct10, sa50, ma500, b19c, w_ma500))
        return

    hdr = (
        f"{'Instance (M, m; t)':<22}  {'P-C&L (2026)':>17}  {'Edge-Drop Ceil':>14}  "
        f"{'Win CT FO':>12}  {'Win CT N20':>12}  {'Global Tabu':>11}  {'Discrete SA':>12}  {'Gain / Note'}"
    )
    print(hdr)
    print("-" * (len(hdr) + 14))
    ct10_pub = float(ct10["published"]["CT_10_sol"]["pub_global_profit"])
    ct10_fo = float(ct10["solvers"]["Windowed_CT_heff_HiGHS"]["profit"])
    ct10_n20 = float(ct10["solvers"]["Windowed_CT_heff_Noisy20SA"]["profit"])
    ct10_dsa = float(ct10["solvers"]["Discrete_SA"]["profit"])
    print(
        f"{'CT_10 (10, 0)':<22}  {ct10_pub:>17,.1f}  {ct10_pub:>14,.1f}  "
        f"{ct10_fo:>12,.1f}  {ct10_n20:>12,.1f}  {'---':>11}  {ct10_dsa:>12,.1f}  "
        f"+{100.0 * (ct10_fo - ct10_pub) / ct10_pub:.1f}% (opt.)"
    )
    sa50_pub_h = float(sa50["published"]["SA_50_HYBRID"]["pub_global_profit"])
    sa50_pub_q = float(sa50["published"]["SA_50_QUANTUM"]["pub_global_profit"])
    sa50_ed = f"{sa50['edge_drop_ceilings']['KL_max25']['true_global_profit']:,.0f}/{sa50['edge_drop_ceilings']['Spectral_max25']['true_global_profit']:,.0f}"
    sa50_fo = float(sa50["solvers"]["Windowed_CT_heff_HiGHS"]["profit"])
    sa50_n20 = float(sa50["solvers"]["Windowed_CT_heff_Noisy20SA"]["profit"])
    sa50_dsa = float(sa50["solvers"]["Discrete_SA"]["profit"])
    print(
        f"{'SA_50 (50, 0)':<22}  {f'{sa50_pub_h:,.1f}/{sa50_pub_q:,.1f}':>17}  {sa50_ed:>14}  "
        f"{sa50_fo:>12,.1f}  {sa50_n20:>12,.1f}  {'---':>11}  {sa50_dsa:>12,.1f}  "
        f"+{100.0 * (sa50_fo - sa50_pub_h) / sa50_pub_h:.2f}% Hyb."
    )
    ma500_ed = f"{fmt_k(ma500['edge_drop_ceilings']['published_KL_16clusters']['true_global_profit'])}/{fmt_k(ma500['edge_drop_ceilings']['published_LS_21clusters']['true_global_profit'])}"
    ma500_pub_s = f"{fmt_k(ma500_kl_h)}/{fmt_k(ma500_ls_h)}"
    ma500_fo_sd = float(ma500["Windowed_CT_heff_HiGHS"]["profit"]["std"])
    ma500_n20_sd = float(ma500["Windowed_CT_heff_Noisy20SA"]["profit"]["std"])
    ma500_dsa_sd = float(ma500["Discrete_SA"]["profit"]["std"])
    ma500_fo_s = f"{ma500_fo_m / 1e3:.1f}k+-{ma500_fo_sd / 1e3:.1f}k"
    ma500_n20_s = f"{ma500_n20_m / 1e3:.1f}k+-{ma500_n20_sd / 1e3:.1f}k"
    ma500_dsa_s = f"{ma500_dsa_m / 1e3:.1f}k+-{ma500_dsa_sd / 1e3:.1f}k"
    print(
        f"{'MA_500 (500, 0)':<22}  {ma500_pub_s:>17}  {ma500_ed:>14}  "
        f"{ma500_fo_s:>12}  {ma500_n20_s:>12}  {'---':>11}  {ma500_dsa_s:>12}  "
        f"{ma500_fo_m / ma500_ls_h:.3f}x-{ma500_fo_m / ma500_kl_h:.3f}x"
    )
    print("-" * (len(hdr) + 14))
    for key, label, is_k in [
        ("SA_50_m5", "SA_50 (50, 5; 5s)", False),
        ("MA_500_m1", "MA_500 (500, 1; 3s)", True),
        ("MA_500_m3", "MA_500 (500, 3; 3s)", True),
        ("MA_500_m5", "MA_500 (500, 5; 30s)", True),
    ]:
        bv = b19c[key]
        ed_vals = [float(v["global_profit"]) for v in bv["competitor_cluster_edgedrop"].values()]
        sols = bv["solvers"]
        fo, n20 = float(sols["CT_FO_HiGHS"]["final_profit"]), float(sols["CT_AL_Noisy20_SA"]["final_profit"])
        tb, dsa = float(sols["Global_Tabu"]["final_profit"]), float(sols["Discrete_SA_PR"]["final_profit"])
        g_low = 100.0 * (min(fo, n20) - max(ed_vals)) / max(ed_vals)
        g_high = 100.0 * (max(fo, n20) - min(ed_vals)) / min(ed_vals)
        same_ed = abs(max(ed_vals) - min(ed_vals)) < 1e-6
        same_g = abs(g_high - g_low) < 0.05
        if is_k:
            ed_s = fmt_k(min(ed_vals)) if same_ed else f"{fmt_k(min(ed_vals))}/{fmt_k(max(ed_vals))}"
            fo_s, n20_s, tb_s, ds_s = fmt_k(fo), fmt_k(n20), fmt_k(tb), fmt_k(dsa)
        else:
            ed_s = f"{min(ed_vals):,.0f}" if same_ed else f"{min(ed_vals):,.0f}/{max(ed_vals):,.0f}"
            fo_s, n20_s, tb_s, ds_s = f"{fo:,.0f}", f"{n20:,.0f}", f"{tb:,.0f}", f"{dsa:,.0f}"
        g_s = f"+{g_low:.1f}% vs ED" if same_g else f"+{g_low:.1f}%--+{g_high:.1f}% vs ED"
        print(f"{label:<22}  {'---':>17}  {ed_s:>14}  {fo_s:>12}  {n20_s:>12}  {tb_s:>11}  {ds_s:>12}  {g_s}")
    print(
        f"\nMA_500 (m=0, n=10): Win CT FO best {fmt_k(ma500_fo_b)} vs N20 best {fmt_k(ma500['Windowed_CT_heff_Noisy20SA']['best_profit'])} "
        f"(p_Holm={fmt_p_plain(w_ma500['MA500:WinCT_HiGHS_vs_WinCT_Noisy20SA']['p_holm'])}); "
        f"Discrete-SA best {fmt_k(ma500['Discrete_SA']['best_profit'])} in {ma500_dsa_t:.2f}s "
        f"(p_Holm={fmt_p_plain(w_ma500['MA500:Discrete_SA_vs_WinCT_HiGHS']['p_holm'])})."
    )


if __name__ == "__main__":
    main()
