"""Table 4: Multi-period structural compression (Panel A; T in {4,8,12}, irregular POS
ladders, stockpiling Gamma <= 0.6; Sec. 5) and equal-time single-threaded CPU tournament
(Panel B; 1-60 s, Stage-1 time t_QPBO charged to budget; Sec. 6).

Usage:
    python -I experiments/tables/table04_multiperiod_tournament.py
    python -I experiments/tables/table04_multiperiod_tournament.py --latex
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    assert_dr_q20_tree,
    fmt_p_math,
    fmt_p_plain,
    fmt_p_tex,
    fmt_pm_plain,
    fmt_pm_tex,
    load_suite_json,
    parse_table_args,
    zero_clamp,
)


def _cell_inline_tex(mean: float | None, std: float | None, bold: bool = False) -> str:
    if mean is None or std is None:
        return r"$0/8$ feas"
    m = zero_clamp(mean, 1)
    sd = zero_clamp(std, 1)
    if bold:
        return f"$\\bm{{{m:.1f}{{\\pm}}{sd:.1f}}}$"
    return f"${m:.1f}{{\\pm}}{sd:.1f}$"


def _cell_inline_plain(mean: float | None, std: float | None) -> str:
    if mean is None or std is None:
        return "0/8 feas"
    return fmt_pm_plain(mean, std, dec=1)


def compute_rlt1_dominicks_means(by_config: dict[str, Any]) -> dict[str, float]:
    tot_n = 0
    s_rlt, s_mcc, s_nav = 0.0, 0.0, 0.0
    unw_rlt: list[float] = []
    unw_mcc: list[float] = []
    for ck in (
        "dominicks_T4_M8_mcap_nob2b",
        "dominicks_T4_M12_mcap_nob2b",
        "dominicks_T8_M8_mcap_nob2b",
        "dominicks_T8_M12_mcap_nob2b",
    ):
        cv = by_config[ck]
        cn = sum(int(lv["n"]) for lv in cv.values())
        c_rlt = sum(int(lv["n"]) * float(lv["temporal_rlt1_probe"]["fix_ratio"]["mean"]) for lv in cv.values()) / cn
        c_mcc = sum(int(lv["n"]) * float(lv["mccormick_lp"]["fix_ratio"]["mean"]) for lv in cv.values()) / cn
        c_nav = sum(int(lv["n"]) * float(lv["naive_ferro_qpbo_p"]["fix_ratio"]["mean"]) for lv in cv.values()) / cn
        tot_n += cn
        s_rlt += cn * c_rlt
        s_mcc += cn * c_mcc
        s_nav += cn * c_nav
        for lv in cv.values():
            unw_rlt.append(float(lv["temporal_rlt1_probe"]["fix_ratio"]["mean"]))
            unw_mcc.append(float(lv["mccormick_lp"]["fix_ratio"]["mean"]))
    assert tot_n == 200
    assert len(unw_rlt) == 16
    return {
        "rlt_weighted": 100.0 * s_rlt / tot_n,
        "mcc_weighted": 100.0 * s_mcc / tot_n,
        "nav_weighted": 100.0 * s_nav / tot_n,
        "rlt_unweighted": 100.0 * sum(unw_rlt) / len(unw_rlt),
        "mcc_unweighted": 100.0 * sum(unw_mcc) / len(unw_mcc),
    }


def render_latex(ctx: dict[str, Any]) -> str:
    rlt = ctx["rlt"]
    mp_recomp = ctx["mp_recomp"]
    s_wber4 = ctx["s_wber4"]
    s_wber8 = ctx["s_wber8"]
    s_wber12 = ctx["s_wber12"]
    p2b = ctx["p2b"]
    w15_t1 = ctx["w15_t1"]
    w15_t30 = ctx["w15_t30"]
    any_cells = ctx["any_cells"]
    s19a_30x4 = ctx["s19a_30x4"]
    s19a_60x8 = ctx["s19a_60x8"]
    s19a_potts = ctx["s19a_potts"]
    f19a_rep = ctx["f19a_rep"]

    def any_cell(cell_key: str, method: str, t_key: str, bold: bool = False) -> str:
        bm = any_cells[cell_key]["by_method"]
        if method not in bm:
            return "---"
        pf = bm[method]["by_t"][t_key]["profit_feas_only"]
        return _cell_inline_tex(pf["mean"], pf["std"], bold=bold)

    def exp15_cell(method: str, t_key: str, bold: bool = False) -> str:
        pf = p2b[method]["by_t"][t_key]["profit_if_feas"]
        return _cell_inline_tex(pf["mean"], pf["std"], bold=bold)

    def exp19_cell(solvers_dict: dict[str, Any], method: str, bold: bool = False) -> str:
        sv = solvers_dict[method]
        if sv["feas_rate"] == 0.0 or sv["profit_if_feas"]["mean"] is None:
            return f"$0/{int(sv['profit_all_zero_if_infeas']['n'])}$ feas"
        pf = sv["profit_if_feas"]
        return _cell_inline_tex(pf["mean"], pf["std"], bold=bold)

    return rf"""\begin{{table}}[tbp]
\centering
\caption{{Multi-period structural compression (Panel~A; $T \in \{{4,8,12\}}$, irregular POS ladders, stockpiling $\Gamma \le 0.6$) and equal-time single-threaded CPU tournament (Panel~B; $1\text{{--}}60\text{{ s}}$, Stage-1 time $t_{{\mathrm{{QPBO}}}}$ charged to budget). Profit cells report single-line $\text{{mean}}\pm\text{{SD}}$; identical-window ablations, \texttt{{AL-dSB}}, and per-suite best-seed values appear in Online Supplement Table~S4.}}
\label{{tab:b4}}
\scriptsize
\setlength{{\tabcolsep}}{{1.1pt}}
\renewcommand{{\arraystretch}}{{1.06}}

\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c l @{{}}}}
\toprule
\multicolumn{{7}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{\textbf{{Panel A: Multi-Period Structural Reduction ($T \in \{{4,8,12\}}$; $\perr \equiv 0$, $\DRq \le 20$) and Global-AL Feasibility Boundary ($t=2\text{{ s}}$)}}}} \\
\midrule
\textbf{{Benchmark (Scale)}} & \shortstack{{\textbf{{Fixing /}}\\[-1pt]\textbf{{Comp.}}}} & \shortstack{{\textbf{{Global AL}}\\[-1pt]\textbf{{Feas.}}}} & \shortstack{{\textbf{{AL Pen.}}\\[-1pt](\%)}} & \shortstack{{\textbf{{HiGHS}}\\[-1pt](\%)}} & \shortstack{{\textbf{{DSA}}\\[-1pt](\%)}} & \textbf{{Test / Note}} \\
\midrule
NBB-DW vs.\ Ferro ($n=220$) & $+{100.0 * mp_recomp['nbb_fix_ratio:NBB_DW_vs_Ferro_allSlices']['mean_diff']:.2f}$ pp & --- & --- & --- & --- & {fmt_p_tex(mp_recomp['nbb_fix_ratio:NBB_DW_vs_Ferro_allSlices']['p_holm'], tight=True)} ($135/81/4$) \\
Temp.\ RLT-1 ($n=200$) & ${rlt['rlt_weighted']:.2f}\%$ (vs.\ ${rlt['mcc_weighted']:.2f}\%$) & --- & --- & --- & --- & {fmt_p_tex(mp_recomp['rlt1_fix_ratio:RLT1_vs_McCormick_allDom']['p_holm'], tight=True)}; ${ctx['rlt1_comp_max']:.1f}\times$ \\
5 POS grids ($\Gamma \le 0.6, n=30$) & ${ctx['nbb_19b_min']:.1f}\text{{--}}{ctx['nbb_19b_max']:.1f}\%$ & $100\%$ submod. & --- & --- & --- & CT2D $\ge {ctx['ct2d_19b_min']:.5f}$ \\
Beer $T{{=}}4, M{{=}}10$ ($120$) & ${ctx['wber4_fix_m']:.2f}{{\pm}}{ctx['wber4_fix_s']:.2f}\%$ & ${100.0 * s_wber4['NBB-DW']['feas_rate']:.0f}\%$ ($0\%$ full) & {fmt_pm_tex(s_wber4['NBB-DW']['gap_pen100_pct']['mean'], s_wber4['NBB-DW']['gap_pen100_pct']['std'], 2, tight=True)} & $0.00{{\pm}}0.00$ & {fmt_pm_tex(s_wber4['Discrete-Move SA']['gap_pen100_pct']['mean'], s_wber4['Discrete-Move SA']['gap_pen100_pct']['std'], 2, tight=True)} & Best ${s_wber4['NBB-DW']['ratio_all_best']:.4f}$ \\
Beer $T{{=}}8, M{{=}}10$ ($240$) & Global AL lim. & $\bm{{{100.0 * s_wber8['NBB-DW']['feas_rate']:.0f}\%}}$ & $\bm{{100.00{{\pm}}0.00}}$ & $0.00{{\pm}}0.00$ & {fmt_pm_tex(s_wber8['Discrete-Move SA']['gap_pen100_pct']['mean'], s_wber8['Discrete-Move SA']['gap_pen100_pct']['std'], 2, tight=True)} & Q20 ($0/0/10$) \\
Beer $T{{=}}12, M{{=}}20$ ($720$) & Global AL lim. & $\bm{{{100.0 * s_wber12['NBB-DW']['feas_rate']:.0f}\%}}$ & $\bm{{100.00{{\pm}}0.00}}$ & {fmt_pm_tex(s_wber12['HiGHS_Stair_2s']['gap_pen100_pct']['mean'], s_wber12['HiGHS_Stair_2s']['gap_pen100_pct']['std'], 2, tight=True)} & {fmt_pm_tex(s_wber12['Discrete-Move SA']['gap_pen100_pct']['mean'], s_wber12['Discrete-Move SA']['gap_pen100_pct']['std'], 2, tight=True)} & Needs 2D win. \\
\bottomrule
\end{{tabular*}}

\vspace{{4pt}}
\setlength{{\tabcolsep}}{{0.9pt}}
\renewcommand{{\arraystretch}}{{1.06}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c c l @{{}}}}
\toprule
\multicolumn{{8}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{\textbf{{Panel B: Equal-Time Single-Threaded CPU Tournament ($K=4, m=5$; 1D rows $T=1$; $\le 24\text{{--}}30$ vars/window; $\text{{mean}}\pm\text{{SD}}$)}}}} \\
\midrule
\textbf{{Suite ($t, n$)}} & \shortstack{{\textbf{{HiGHS}}\\[-1pt]\textbf{{Stair}}}} & \shortstack{{\textbf{{CT/2D}}\\[-1pt]\textbf{{FO-HiGHS}}}} & \shortstack{{\textbf{{CT/2D}}\\[-1pt]\textbf{{AL-SA}}}} & \shortstack{{\textbf{{CT/2D}}\\[-1pt]\textbf{{AL-N20}}}} & \shortstack{{\textbf{{Global}}\\[-1pt]\textbf{{Tabu}}}} & \shortstack{{\textbf{{Discrete}}\\[-1pt]\textbf{{SA}}}} & \textbf{{Note}} \\
\midrule
Potts $60$ ($1$s,$12$) & {exp15_cell('HiGHS_Stair', '1')} & {exp15_cell('CT_FO_HiGHS', '1')} & {exp15_cell('CT_AL_SA', '1')} & --- & {exp15_cell('Global_Tabu', '1')} & {exp15_cell('Global_SA', '1', bold=True)} & Lag\textsuperscript{{a}} {fmt_p_tex(w15_t1['CT_FO_vs_HiGHS_Stair']['p_holm'], tight=True)} \\
Potts $60$ ($5$s,$12$) & {exp15_cell('HiGHS_Stair', '5')} & {exp15_cell('CT_FO_HiGHS', '5', bold=True)} & {exp15_cell('CT_AL_SA', '5')} & --- & {exp15_cell('Global_Tabu', '5')} & {exp15_cell('Global_SA', '5')} & CT FO leads \\
Potts $60$ ($30$s,$12$) & {exp15_cell('HiGHS_Stair', '30', bold=True)} & {exp15_cell('CT_FO_HiGHS', '30')} & {exp15_cell('CT_AL_SA', '30')} & --- & {exp15_cell('Global_Tabu', '30')} & {exp15_cell('Global_SA', '30')} & $>$Tabu {fmt_p_tex(w15_t30['CT_FO_vs_Global_Tabu']['p_holm'], tight=True)} \\
\addlinespace[1.5pt]
Potts $100$ ($5$s,$6$) & {any_cell('hard_potts_large__M100', 'HiGHS_Stair', '5')} & {any_cell('hard_potts_large__M100', 'CT_FO_HiGHS', '5', bold=True)} & {any_cell('hard_potts_large__M100', 'CT_AL_SA', '5')} & {any_cell('hard_potts_large__M100', 'CT_AL_Noisy20_SA', '5')} & {any_cell('hard_potts_large__M100', 'Global_Tabu', '5')} & {any_cell('hard_potts_large__M100', 'Discrete_Move_SA', '5')} & $9/0/0$ {fmt_p_tex(ctx['p_pool_cons'], tight=True)}\textsuperscript{{b}} \\
Potts $100$ ($15$s,$6$) & {any_cell('hard_potts_large__M100', 'HiGHS_Stair', '15')} & {any_cell('hard_potts_large__M100', 'CT_FO_HiGHS', '15', bold=True)} & {any_cell('hard_potts_large__M100', 'CT_AL_SA', '15')} & {any_cell('hard_potts_large__M100', 'CT_AL_Noisy20_SA', '15')} & {any_cell('hard_potts_large__M100', 'Global_Tabu', '15')} & {any_cell('hard_potts_large__M100', 'Discrete_Move_SA', '15')} & $15$s parity \\
Potts $150$\textsuperscript{{c}} ($5$s,$3$) & {any_cell('hard_potts_large__M150', 'HiGHS_Stair', '5')} & {any_cell('hard_potts_large__M150', 'CT_FO_HiGHS', '5', bold=True)} & {any_cell('hard_potts_large__M150', 'CT_AL_SA', '5')} & --- & {any_cell('hard_potts_large__M150', 'Global_Tabu', '5')} & --- & Pilot $+{ctx['m150_t5_diff']:.1f}$ \\
Potts $150$\textsuperscript{{c}} ($60$s,$3$) & {any_cell('hard_potts_large__M150', 'HiGHS_Stair', '60', bold=True)} & {any_cell('hard_potts_large__M150', 'CT_FO_HiGHS', '60')} & {any_cell('hard_potts_large__M150', 'CT_AL_SA', '60')} & --- & {any_cell('hard_potts_large__M150', 'Global_Tabu', '60')} & --- & $60$s cross. \\
Hybrid $100$ ($5$s,$5$) & {any_cell('hybrid_core__M100', 'HiGHS_Stair', '5', bold=True)} & {any_cell('hybrid_core__M100', 'CT_FO_HiGHS', '5', bold=True)} & {any_cell('hybrid_core__M100', 'CT_AL_SA', '5')} & {any_cell('hybrid_core__M100', 'CT_AL_Noisy20_SA', '5')} & {any_cell('hybrid_core__M100', 'Global_Tabu', '5')} & {any_cell('hybrid_core__M100', 'Discrete_Move_SA', '5', bold=True)} & ${ctx['hyb_fix']:.1f}\%$ fix \\
\addlinespace[1.5pt]
2D Dom.\ $30{{\times}}4$ ($2$s,$8$) & {exp19_cell(s19a_30x4, 'HiGHS_Stair')} & {exp19_cell(s19a_30x4, 'CT2D_FO_HiGHS', bold=True)} & {exp19_cell(s19a_30x4, 'CT2D_AL_SA')} & {exp19_cell(s19a_30x4, 'CT2D_AL_Noisy20_SA')} & {exp19_cell(s19a_30x4, 'Global_Tabu')} & {exp19_cell(s19a_30x4, 'Global_Discrete_SA')} & ${ctx['dom30x4_fix']:.1f}\%$ fix \\
2D Dom.\ $60{{\times}}8$\textsuperscript{{d}} ($2$s,$8$) & {exp19_cell(s19a_60x8, 'HiGHS_Stair')} & {exp19_cell(s19a_60x8, 'CT2D_FO_HiGHS', bold=True)} & {exp19_cell(s19a_60x8, 'CT2D_AL_SA')} & {exp19_cell(s19a_60x8, 'CT2D_AL_Noisy20_SA')} & {exp19_cell(s19a_60x8, 'Global_Tabu')} & {exp19_cell(s19a_60x8, 'Global_Discrete_SA')} & $8/0/0$ MIP \\
2D Potts $60{{\times}}8$ ($2$s,$8$) & {exp19_cell(s19a_potts, 'HiGHS_Stair')} & {exp19_cell(s19a_potts, 'CT2D_FO_HiGHS')} & {exp19_cell(s19a_potts, 'CT2D_AL_SA')} & {exp19_cell(s19a_potts, 'CT2D_AL_Noisy20_SA')} & {exp19_cell(s19a_potts, 'Global_Tabu')} & {exp19_cell(s19a_potts, 'Global_Discrete_SA', bold=True)} & $0\%$ fix \\
\bottomrule
\end{{tabular*}}

\par\vspace{{2pt}}
\raggedright\scriptsize
In Panel~A, penalized gaps assign $100\%$ gap to infeasible runs; \texttt{{Temp.\ RLT-1}} reports the exact instance-weighted mean over $n=200$ Dominick's calendars (${rlt['rlt_weighted']:.2f}\%$ vs.\ ${rlt['mcc_weighted']:.2f}\%$ McCormick LP and ${rlt['nav_weighted']:.2f}\%$ naive; see Online Supplement Table~S4 for per-configuration means).
\textsuperscript{{a}}On $M=60$ Potts ($1\text{{ s}}$), unskipped Stage-1 probing (${ctx['p15_time_m']:.2f}\pm{ctx['p15_time_s']:.2f}\text{{ s}}$, $0\%$ fixing) delays \texttt{{CT\_FO\_HiGHS}}; adaptive pre-screening skips pure-Potts probing on $M\in\{{100,150\}}$ in ${ctx['m100_prep']:.3f}\text{{--}}{ctx['m150_prep']:.3f}\text{{ s}}$ (Hybrid $100$ retains Stage~1 in ${ctx['hyb_prep']:.2f}\text{{ s}}$).
\textsuperscript{{b}}Pooled $M\in\{{100,150\}}$ ($n=9$, $5\text{{ s}}$) conservative $8$-test Holm $\pHolm={fmt_p_math(ctx['p_pool_cons'])}$ (exact $p_{{\mathrm{{raw}}}}={fmt_p_math(ctx['p_pool_raw'])}$; $9/0/0$); \texttt{{CT AL-dSB}} attains ${ctx['m100_dsb']:.1f}$ at $M=100, 5\text{{ s}}$ (full column in Table~S4).
\textsuperscript{{c}}Descriptive $n=3$ scale pilot (\texttt{{Discrete-SA}} not run at $M=150$).
\textsuperscript{{d}}$N=1{{,}}440$ DW variables ($\le 24$ vars/window; OJ/Tuna tiled to $M=60$ with perturbed margins); on representative 2D Potts $60\times 8$ at $30\text{{ s}}$, \texttt{{HiGHS\_Stair}} reaches ${f19a_rep['HiGHS_Stair']['final_profit']:.1f}$ vs.\ ${f19a_rep['CT2D_FO_HiGHS']['final_profit']:.1f}$ (\texttt{{CT2D\_FO\_HiGHS}}).
\end{{table}}"""


def main() -> None:
    args = parse_table_args("Table 4: Multi-period compression and equal-time CPU tournament (Secs. 5-6).")
    mp = load_suite_json("multiperiod_rlt1", "nbb_and_rlt1_summary.json")
    sh = load_suite_json("multiperiod_rlt1", "rlt1_shields.json")
    rc = load_suite_json("polyhedral_crossover", "rank_crossover_and_rlt1.json")
    win = load_suite_json("windowed_tournament", "anytime_and_ablation.json")
    sp = load_suite_json("windowed_tournament", "spatiotemporal_and_external.json")
    ts = load_suite_json("summary", "track_summary.json")

    for name, obj in (("mp", mp), ("sh", sh), ("win", win), ("sp", sp)):
        assert_dr_q20_tree(obj, name)

    mp_recomp = ts["recomputed_wilcoxon_holm"]["multiperiod_persistence_fix_ratios"]
    rlt = compute_rlt1_dominicks_means(mp["temporal_rlt1_mcap_nob2b"]["by_config"])
    assert round(rlt["rlt_weighted"], 4) == 86.0964
    assert round(rlt["rlt_unweighted"], 4) == 85.5552
    assert round(rlt["mcc_weighted"], 4) == 30.9740
    assert round(rlt["mcc_unweighted"], 4) == 29.9429
    assert round(rlt["nav_weighted"], 4) == 21.5521
    assert abs((rlt["rlt_weighted"] - rlt["mcc_weighted"]) - 100.0 * float(mp_recomp["rlt1_fix_ratio:RLT1_vs_McCormick_allDom"]["mean_diff"])) < 1e-6
    assert abs((rlt["rlt_weighted"] - rlt["nav_weighted"]) - 100.0 * float(mp_recomp["rlt1_fix_ratio:RLT1_vs_NaiveFerro_allDom"]["mean_diff"])) < 1e-6

    g19b = sp["exp19b_nonuniform_grids_stockpiling"]["summary_by_grid_gamma"]
    nbb_19b_min = 100.0 * min(float(v["nbb_fix_ratio"]["mean"]) for v in g19b.values())
    nbb_19b_max = 100.0 * max(float(v["nbb_fix_ratio"]["mean"]) for v in g19b.values())
    ct2d_19b_min = min(float(v["ct2d_al_ratio"]["mean"]) for v in g19b.values())
    assert round(nbb_19b_min, 2) == 94.0 and round(nbb_19b_max, 2) == 98.67

    t_slices = mp["multiperiod_nbb_dw"]["tournament_by_slice"]
    s_wber4 = t_slices["wber_T4_M10_lm3"]["solvers"]
    s_wber8 = t_slices["wber_T8_M10_lm3"]["solvers"]
    s_wber12 = t_slices["wber_T12_M20_lm3"]["solvers"]
    wber4_fix_m = 100.0 * float(s_wber4["NBB-DW"]["fix_ratio"]["mean"])
    wber4_fix_s = 100.0 * float(s_wber4["NBB-DW"]["fix_ratio"]["std"])
    assert round(wber4_fix_m, 2) == 94.33 and round(wber4_fix_s, 2) == 3.06
    assert float(s_wber8["NBB-DW"]["feas_rate"]) == 0.0 and float(s_wber12["NBB-DW"]["feas_rate"]) == 0.0

    rlt1_comp_max = float(
        [r for r in rc["exp_17d_temporal_rlt1_phase"]["complexity_scaling_table"] if r["M"] == 100 and r["T"] == 12][0][
            "pair_compression_same_level_x"
        ]
    )
    assert round(rlt1_comp_max, 2) == 131.67

    p_pool_rec = win["anytime_tournament"]["hard_potts_pooled_wilcoxon_holm"][
        "hard_pool_t5s__CT_FO_HiGHS_vs_HiGHS_Stair"
    ]
    p_pool_cons = float(p_pool_rec["p_holm"])
    p_pool_raw = float(p_pool_rec["p_raw"])
    assert round(p_pool_cons, 5) == 0.03125

    any_cells = win["anytime_tournament"]["by_cell"]
    p2b = sh["exp2_fair_windowed_benchmark"]["part2b_summary"]
    p15_time_m = float(sh["exp2_fair_windowed_benchmark"]["p1_time_s"]["mean"])
    p15_time_s = float(sh["exp2_fair_windowed_benchmark"]["p1_time_s"]["std"])
    w15_t1 = sh["exp2_fair_windowed_benchmark"]["part2b_wilcoxon_holm_by_t"]["t1s"]
    w15_t30 = sh["exp2_fair_windowed_benchmark"]["part2b_wilcoxon_holm_by_t"]["t30s"]

    s19a_30x4 = sp["exp19a_2d_spatiotemporal"]["summary_dom_30x4_t2s"]["solvers"]
    s19a_60x8 = sp["exp19a_2d_spatiotemporal"]["summary_dom_60x8_t2s"]["solvers"]
    s19a_potts = sp["exp19a_2d_spatiotemporal"]["summary_potts_60x8_t2s"]["solvers"]
    f19a_rep = sp["exp19a_2d_spatiotemporal"]["flagship_potts_60x8_anytime_2_10_30s"]["solvers"]

    m100_fo = float(any_cells["hard_potts_large__M100"]["by_method"]["CT_FO_HiGHS"]["by_t"]["5"]["profit_feas_only"]["mean"])
    m100_dsb = float(any_cells["hard_potts_large__M100"]["by_method"]["CT_AL_dSB"]["by_t"]["5"]["profit_feas_only"]["mean"])
    m150_hs60 = float(any_cells["hard_potts_large__M150"]["by_method"]["HiGHS_Stair"]["by_t"]["60"]["profit_feas_only"]["mean"])
    m150_t5_diff = (
        float(any_cells["hard_potts_large__M150"]["by_method"]["CT_FO_HiGHS"]["by_t"]["5"]["profit_feas_only"]["mean"])
        - float(any_cells["hard_potts_large__M150"]["by_method"]["HiGHS_Stair"]["by_t"]["5"]["profit_feas_only"]["mean"])
    )
    assert round(p15_time_m, 3) == 1.549
    assert round(m100_fo, 2) == 2435.88
    assert round(m100_dsb, 2) == 2438.01
    assert round(m150_hs60, 2) == 3850.68
    assert round(float(s19a_60x8["CT2D_FO_HiGHS"]["profit_if_feas"]["mean"]), 2) == 5624.45
    assert round(float(s19a_potts["Global_Discrete_SA"]["profit_if_feas"]["mean"]), 2) == 7508.49

    ctx = {
        "rlt": rlt,
        "mp_recomp": mp_recomp,
        "s_wber4": s_wber4,
        "s_wber8": s_wber8,
        "s_wber12": s_wber12,
        "wber4_fix_m": wber4_fix_m,
        "wber4_fix_s": wber4_fix_s,
        "nbb_19b_min": nbb_19b_min,
        "nbb_19b_max": nbb_19b_max,
        "ct2d_19b_min": ct2d_19b_min,
        "rlt1_comp_max": rlt1_comp_max,
        "p2b": p2b,
        "p15_time_m": p15_time_m,
        "p15_time_s": p15_time_s,
        "w15_t1": w15_t1,
        "w15_t30": w15_t30,
        "any_cells": any_cells,
        "m100_prep": float(any_cells["hard_potts_large__M100"]["stage1_prep_s"]["mean"]),
        "m150_prep": float(any_cells["hard_potts_large__M150"]["stage1_prep_s"]["mean"]),
        "hyb_prep": float(any_cells["hybrid_core__M100"]["stage1_prep_s"]["mean"]),
        "hyb_fix": 100.0 * float(any_cells["hybrid_core__M100"]["stage1_fix_ratio"]["mean"]),
        "dom30x4_fix": 100.0 * float(sp["exp19a_2d_spatiotemporal"]["summary_dom_30x4_t2s"]["p1_fix_ratio"]["mean"]),
        "m100_dsb": m100_dsb,
        "m150_t5_diff": m150_t5_diff,
        "p_pool_cons": p_pool_cons,
        "p_pool_raw": p_pool_raw,
        "s19a_30x4": s19a_30x4,
        "s19a_60x8": s19a_60x8,
        "s19a_potts": s19a_potts,
        "f19a_rep": f19a_rep,
    }

    if args.latex:
        print(render_latex(ctx))
        return

    print("[Panel A: Multi-Period Structural Reduction (T in {4,8,12}; p_err=0, DR_q20<=20) & Global-AL Boundary (t=2s)]")
    hdr_a = f"{'Benchmark (Scale)':<30}  {'Fixing/Comp.':<22}  {'GlobAL Feas':>11}  {'AL Pen(%)':>11}  {'HiGHS(%)':>9}  {'DSA(%)':>9}  {'Note'}"
    print(hdr_a)
    print("-" * (len(hdr_a) + 18))
    nbb_diff_s = f"+{100.0 * mp_recomp['nbb_fix_ratio:NBB_DW_vs_Ferro_allSlices']['mean_diff']:.2f} pp"
    rlt_comp_s = f"{rlt['rlt_weighted']:.2f}% (vs {rlt['mcc_weighted']:.2f}%)"
    grid_rng_s = f"{nbb_19b_min:.1f}-{nbb_19b_max:.1f}%"
    print(
        f"{'NBB-DW vs. Ferro (n=220)':<30}  {nbb_diff_s:<22}  "
        f"{'---':>11}  {'---':>11}  {'---':>9}  {'---':>9}  "
        f"p={fmt_p_plain(mp_recomp['nbb_fix_ratio:NBB_DW_vs_Ferro_allSlices']['p_holm'])} (135/81/4)"
    )
    print(
        f"{'Temp. RLT-1 (n=200)':<30}  {rlt_comp_s:<22}  "
        f"{'---':>11}  {'---':>11}  {'---':>9}  {'---':>9}  "
        f"p={fmt_p_plain(mp_recomp['rlt1_fix_ratio:RLT1_vs_McCormick_allDom']['p_holm'])}; {rlt1_comp_max:.1f}x"
    )
    print(
        f"{'5 POS grids (Gamma<=0.6,n=30)':<30}  {grid_rng_s:<22}  "
        f"{'100% submod':>11}  {'---':>11}  {'---':>9}  {'---':>9}  CT2D >= {ct2d_19b_min:.5f}"
    )
    for lbl, sl, fix_s, note in [
        ("Beer T=4, M=10 (120)", s_wber4, f"{wber4_fix_m:.2f}+-{wber4_fix_s:.2f}%", f"Best {s_wber4['NBB-DW']['ratio_all_best']:.4f}"),
        ("Beer T=8, M=10 (240)", s_wber8, "Global AL lim.", "Q20 (0/0/10)"),
        ("Beer T=12, M=20 (720)", s_wber12, "Global AL lim.", "Needs 2D win."),
    ]:
        feas_s = f"{100.0 * sl['NBB-DW']['feas_rate']:.0f}%"
        al_s = fmt_pm_plain(sl["NBB-DW"]["gap_pen100_pct"]["mean"], sl["NBB-DW"]["gap_pen100_pct"]["std"])
        hs_key = "HiGHS_Stair_2s" if "HiGHS_Stair_2s" in sl else None
        hs_s = fmt_pm_plain(sl[hs_key]["gap_pen100_pct"]["mean"], sl[hs_key]["gap_pen100_pct"]["std"]) if hs_key else "0.00+-0.00"
        dsa_s = fmt_pm_plain(sl["Discrete-Move SA"]["gap_pen100_pct"]["mean"], sl["Discrete-Move SA"]["gap_pen100_pct"]["std"])
        print(f"{lbl:<30}  {fix_s:<22}  {feas_s:>11}  {al_s:>11}  {hs_s:>9}  {dsa_s:>9}  {note}")

    print("\n[Panel B: Equal-Time Single-Threaded CPU Tournament (K=4, m=5; mean +- SD)]")
    hdr_b = (
        f"{'Suite (t, n)':<24}  {'HiGHS Stair':>13}  {'CT/2D FO':>13}  {'CT/2D AL-SA':>13}  "
        f"{'CT/2D AL-N20':>13}  {'Global Tabu':>13}  {'Discrete SA':>13}  {'Note'}"
    )
    print(hdr_b)
    print("-" * (len(hdr_b) + 12))

    def _p_row(label: str, hs: str, fo: str, sa: str, n20: str, tb: str, dsa: str, note: str) -> None:
        print(f"{label:<24}  {hs:>13}  {fo:>13}  {sa:>13}  {n20:>13}  {tb:>13}  {dsa:>13}  {note}")

    for t_key, note in [
        ("1", f"Lag p={fmt_p_plain(w15_t1['CT_FO_vs_HiGHS_Stair']['p_holm'])}"),
        ("5", "CT FO leads"),
        ("30", f">Tabu p={fmt_p_plain(w15_t30['CT_FO_vs_Global_Tabu']['p_holm'])}"),
    ]:
        _p_row(
            f"Potts 60 ({t_key}s,12)",
            _cell_inline_plain(p2b["HiGHS_Stair"]["by_t"][t_key]["profit_if_feas"]["mean"], p2b["HiGHS_Stair"]["by_t"][t_key]["profit_if_feas"]["std"]),
            _cell_inline_plain(p2b["CT_FO_HiGHS"]["by_t"][t_key]["profit_if_feas"]["mean"], p2b["CT_FO_HiGHS"]["by_t"][t_key]["profit_if_feas"]["std"]),
            _cell_inline_plain(p2b["CT_AL_SA"]["by_t"][t_key]["profit_if_feas"]["mean"], p2b["CT_AL_SA"]["by_t"][t_key]["profit_if_feas"]["std"]),
            "---",
            _cell_inline_plain(p2b["Global_Tabu"]["by_t"][t_key]["profit_if_feas"]["mean"], p2b["Global_Tabu"]["by_t"][t_key]["profit_if_feas"]["std"]),
            _cell_inline_plain(p2b["Global_SA"]["by_t"][t_key]["profit_if_feas"]["mean"], p2b["Global_SA"]["by_t"][t_key]["profit_if_feas"]["std"]),
            note,
        )

    def _any_p(cell_key: str, method: str, t_key: str) -> str:
        bm = any_cells[cell_key]["by_method"]
        if method not in bm:
            return "---"
        pf = bm[method]["by_t"][t_key]["profit_feas_only"]
        return _cell_inline_plain(pf["mean"], pf["std"])

    for label, ck, tk, note in [
        ("Potts 100 (5s,6)", "hard_potts_large__M100", "5", f"9/0/0 p={fmt_p_plain(p_pool_cons)}"),
        ("Potts 100 (15s,6)", "hard_potts_large__M100", "15", "15s parity"),
        ("Potts 150 (5s,3)", "hard_potts_large__M150", "5", f"Pilot +{m150_t5_diff:.1f}"),
        ("Potts 150 (60s,3)", "hard_potts_large__M150", "60", "60s cross."),
        ("Hybrid 100 (5s,5)", "hybrid_core__M100", "5", f"{ctx['hyb_fix']:.1f}% fix"),
    ]:
        _p_row(
            label,
            _any_p(ck, "HiGHS_Stair", tk),
            _any_p(ck, "CT_FO_HiGHS", tk),
            _any_p(ck, "CT_AL_SA", tk),
            _any_p(ck, "CT_AL_Noisy20_SA", tk),
            _any_p(ck, "Global_Tabu", tk),
            _any_p(ck, "Discrete_Move_SA", tk),
            note,
        )

    def _e19_p(sd: dict[str, Any], method: str) -> str:
        sv = sd[method]
        if sv["feas_rate"] == 0.0 or sv["profit_if_feas"]["mean"] is None:
            return f"0/{int(sv['profit_all_zero_if_infeas']['n'])} feas"
        return _cell_inline_plain(sv["profit_if_feas"]["mean"], sv["profit_if_feas"]["std"])

    for label, sd, note in [
        ("2D Dom. 30x4 (2s,8)", s19a_30x4, f"{ctx['dom30x4_fix']:.1f}% fix"),
        ("2D Dom. 60x8 (2s,8)", s19a_60x8, "8/0/0 MIP"),
        ("2D Potts 60x8 (2s,8)", s19a_potts, "0% fix"),
    ]:
        _p_row(
            label,
            _e19_p(sd, "HiGHS_Stair"),
            _e19_p(sd, "CT2D_FO_HiGHS"),
            _e19_p(sd, "CT2D_AL_SA"),
            _e19_p(sd, "CT2D_AL_Noisy20_SA"),
            _e19_p(sd, "Global_Tabu"),
            _e19_p(sd, "Global_Discrete_SA"),
            note,
        )


if __name__ == "__main__":
    main()
