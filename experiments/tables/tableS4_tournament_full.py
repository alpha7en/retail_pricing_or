"""Online Supplement Table S4: Extended multi-period Temporal RLT-1 breakdown (Panel A;
reconciling the exact n=200 instance-weighted mean of 86.10% against the 16-cell unweighted
macro-mean of 85.56%) and full equal-time CPU tournament ledger including identical-window
ablations, CT AL-dSB, and per-suite best-seed values (Panel B; Online Supplement Sec. S4).

Usage:
    python -I experiments/tables/tableS4_tournament_full.py
    python -I experiments/tables/tableS4_tournament_full.py --latex
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    assert_dr_q20_tree,
    fmt_p_plain,
    fmt_p_tex,
    fmt_pm_plain,
    load_suite_json,
    parse_table_args,
    zero_clamp,
)

RLT_CONFIG_ORDER = [
    ("dominicks_T4_M8_mcap_nob2b", "Dominick's T=4, M=8 (4x n=15)", r"Dominick's $T=4, M=8$ ($4\times n=15$)"),
    ("dominicks_T4_M12_mcap_nob2b", "Dominick's T=4, M=12 (4x n=15)", r"Dominick's $T=4, M=12$ ($4\times n=15$)"),
    ("dominicks_T8_M8_mcap_nob2b", "Dominick's T=8, M=8 (4x n=10)", r"Dominick's $T=8, M=8$ ($4\times n=10$)"),
    ("dominicks_T8_M12_mcap_nob2b", "Dominick's T=8, M=12 (4x n=10)", r"Dominick's $T=8, M=12$ ($4\times n=10$)"),
    ("NC_potts_mcap_nob2b", "Pure-Potts control (T=4, M=8)", r"Pure-Potts control ($T=4, M=8$)"),
]


def _cell_stack_tex(mean: float | None, std: float | None, best: float | None, bold: bool = False) -> str:
    if mean is None or std is None or best is None:
        return r"$0/8$ feas"
    m = zero_clamp(mean, 1)
    sd = zero_clamp(std, 1)
    b = zero_clamp(best, 1)
    if bold:
        top = f"$\\bm{{{m:.1f}{{\\pm}}{sd:.1f}}}$"
        bot = f"\\textbf{{({b:.1f})}}"
    else:
        top = f"${m:.1f}{{\\pm}}{sd:.1f}$"
        bot = f"({b:.1f})"
    return rf"\shortstack{{{top}\\[-1pt]{bot}}}"


def _cell_stack_plain(mean: float | None, std: float | None, best: float | None) -> str:
    if mean is None or std is None:
        return "0/8 feas"
    base = fmt_pm_plain(mean, std, dec=1)
    if best is None:
        return base
    return f"{base} ({zero_clamp(best, 1):.1f})"


def render_latex(ctx: dict[str, Any]) -> str:
    rlt_rows = ctx["rlt_rows"]
    w10b_m60 = ctx["w10b_m60"]
    w10b_m100 = ctx["w10b_m100"]
    win_recomp = ctx["win_recomp"]
    p2b = ctx["p2b"]
    w15_t1 = ctx["w15_t1"]
    w15_t30 = ctx["w15_t30"]
    any_cells = ctx["any_cells"]
    s19a_30x4 = ctx["s19a_30x4"]
    s19a_60x8 = ctx["s19a_60x8"]
    s19a_potts = ctx["s19a_potts"]

    def w10b_cell(d_sol: dict[str, Any], method: str, bold: bool = False, include_best: bool = True) -> str:
        fp = d_sol[method]["final_profit"]
        if not include_best:
            top = f"${zero_clamp(fp['mean'], 1):.1f}{{\\pm}}{zero_clamp(fp['std'], 1):.1f}$"
            return (r"\textbf{" + top + "}") if bold else top
        return _cell_stack_tex(fp["mean"], fp["std"], fp["best"], bold=bold)

    def any_stack(cell_key: str, method: str, t_key: str, bold: bool = False) -> str:
        bm = any_cells[cell_key]["by_method"]
        if method not in bm:
            return "---"
        pf = bm[method]["by_t"][t_key]["profit_feas_only"]
        return _cell_stack_tex(pf["mean"], pf["std"], pf["best"], bold=bold)

    def exp15_stack(method: str, t_key: str, bold: bool = False) -> str:
        pf = p2b[method]["by_t"][t_key]["profit_if_feas"]
        return _cell_stack_tex(pf["mean"], pf["std"], pf["max"], bold=bold)

    def exp19_stack(sd: dict[str, Any], method: str, bold: bool = False) -> str:
        sv = sd[method]
        if sv["feas_rate"] == 0.0 or sv["profit_if_feas"]["mean"] is None:
            return f"$0/{int(sv['profit_all_zero_if_infeas']['n'])}$ feas"
        pf = sv["profit_if_feas"]
        return _cell_stack_tex(pf["mean"], pf["std"], pf["max"], bold=bold)

    s4a_rows = "\n".join(
        f"{row['tex_label']} & ${row['n']}$ & ${row['rlt1']:.2f}\\%$ & ${row['mcc']:.2f}\\%$ & "
        f"${row['nav']:.2f}\\%$ & $+{row['rlt1'] - row['mcc']:.2f}$ pp \\\\"
        for row in rlt_rows
    )

    return rf"""\begin{{table}}[tbp]
\centering
\caption{{Extended multi-period \texttt{{Temporal RLT-1}} breakdown (Panel~A; reconciling the exact $n=200$ instance-weighted mean of ${ctx['rlt_w']:.2f}\%$ against the $16$-cell unweighted macro-mean of ${ctx['rlt_u']:.2f}\%$) and full equal-time CPU tournament ledger with identical-window ablations, \texttt{{CT AL-dSB}}, and per-suite best-seed values (Panel~B; top: $\text{{mean}}\pm\text{{SD}}$, bottom: best).}}
\label{{tab:s4}}
\scriptsize
\setlength{{\tabcolsep}}{{2.4pt}}
\renewcommand{{\arraystretch}}{{1.04}}

\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c @{{}}}}
\toprule
\multicolumn{{6}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{\textbf{{Panel A: Per-Configuration \texttt{{Temporal RLT-1}} Persistence Breakdown (Monthly-Cap Only, $\lammenu\in\{{0,1,3,6\}}$)}}}} \\
\midrule
\textbf{{Configuration}} & $n$ & \textbf{{Temp.\ RLT-1}} & \textbf{{McCormick LP}} & \textbf{{Naive QPBO-P}} & \textbf{{RLT-1 vs.\ McC}} \\
\midrule
{s4a_rows}
\midrule
\textbf{{Dominick's weighted mean (primary)}} & $\bm{{200}}$ & $\bm{{{ctx['rlt_w']:.2f}\%}}$ & $\bm{{{ctx['mcc_w']:.2f}\%}}$ & $\bm{{{ctx['nav_w']:.2f}\%}}$ & $\bm{{+{ctx['rlt_w'] - ctx['mcc_w']:.2f}}}$ \textbf{{pp}} \\
Dominick's unweighted macro-mean & $16$ cells & ${ctx['rlt_u']:.2f}\%$ & ${ctx['mcc_u']:.2f}\%$ & --- & $+{ctx['rlt_u'] - ctx['mcc_u']:.2f}$ pp \\
\bottomrule
\end{{tabular*}}

\vspace{{4pt}}
\setlength{{\tabcolsep}}{{0.5pt}}
\renewcommand{{\arraystretch}}{{0.96}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c c c l @{{}}}}
\toprule
\multicolumn{{9}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{\textbf{{Panel B: Full Tournament Ledger Including Identical-Window Ablations, \texttt{{CT AL-dSB}}, and Best-Seed Values ($K=4, m=5$)}}}} \\
\midrule
\shortstack[l]{{\textbf{{Suite}}\\[-1pt]($t, n$)}} & \shortstack{{\textbf{{HiGHS}}\\[-1pt]\textbf{{Stair}}}} & \shortstack{{\textbf{{CT/2D}}\\[-1pt]\textbf{{FO-HiGHS}}}} & \shortstack{{\textbf{{CT/2D}}\\[-1pt]\textbf{{AL-SA}}}} & \shortstack{{\textbf{{CT}}\\[-1pt]\textbf{{AL-dSB}}}} & \shortstack{{\textbf{{CT/2D}}\\[-1pt]\textbf{{AL-N20}}}} & \shortstack{{\textbf{{Global}}\\[-1pt]\textbf{{Tabu}}}} & \shortstack{{\textbf{{Discrete}}\\[-1pt]\textbf{{SA}}}} & \textbf{{Note}} \\
\midrule
\shortstack[l]{{Id.\ win.\textsuperscript{{a}}\\[-1pt]$60$; $n=10$}} & --- & {w10b_cell(w10b_m60, 'FO_HiGHS', bold=True)} & {w10b_cell(w10b_m60, 'AL_SA')} & {w10b_cell(w10b_m60, 'AL_dSB')} & {w10b_cell(w10b_m60, 'AL_Noisy20_SA')} & {w10b_cell(w10b_m60, 'Win_Tabu', include_best=False)} & --- & \shortstack[l]{{AL$>$Lin\\[-1pt]{fmt_p_tex(win_recomp['ablation_profit:AL_SA_vs_Linear_SA']['p_holm'], tight=True)}}} \\
\shortstack[l]{{Id.\ win.\textsuperscript{{a}}\\[-1pt]$100$; $n=10$}} & --- & {w10b_cell(w10b_m100, 'FO_HiGHS', bold=True)} & {w10b_cell(w10b_m100, 'AL_SA')} & {w10b_cell(w10b_m100, 'AL_dSB')} & {w10b_cell(w10b_m100, 'AL_Noisy20_SA')} & {w10b_cell(w10b_m100, 'Win_Tabu', include_best=False)} & --- & \shortstack[l]{{CT$>$RB\\[-1pt]{fmt_p_tex(win_recomp['ablation_profit:FO_HiGHS_CT_vs_RB_ctrl']['p_holm'], tight=True)}}} \\
\addlinespace[1pt]
\shortstack[l]{{Potts $60$\\[-1pt]$1$s, $n{{=}}12$}} & {exp15_stack('HiGHS_Stair', '1')} & {exp15_stack('CT_FO_HiGHS', '1')} & {exp15_stack('CT_AL_SA', '1')} & --- & --- & {exp15_stack('Global_Tabu', '1')} & {exp15_stack('Global_SA', '1', bold=True)} & \shortstack[l]{{Lag\\[-1pt]{fmt_p_tex(w15_t1['CT_FO_vs_HiGHS_Stair']['p_holm'], tight=True)}}} \\
\shortstack[l]{{Potts $60$\\[-1pt]$5$s, $n{{=}}12$}} & {exp15_stack('HiGHS_Stair', '5')} & {exp15_stack('CT_FO_HiGHS', '5', bold=True)} & {exp15_stack('CT_AL_SA', '5')} & --- & --- & {exp15_stack('Global_Tabu', '5')} & {exp15_stack('Global_SA', '5')} & \shortstack[l]{{CT FO\\[-1pt]leads $5$s}} \\
\shortstack[l]{{Potts $60$\\[-1pt]$30$s, $n{{=}}12$}} & {exp15_stack('HiGHS_Stair', '30', bold=True)} & {exp15_stack('CT_FO_HiGHS', '30')} & {exp15_stack('CT_AL_SA', '30')} & --- & --- & {exp15_stack('Global_Tabu', '30')} & {exp15_stack('Global_SA', '30')} & \shortstack[l]{{$>$Tabu\\[-1pt]{fmt_p_tex(w15_t30['CT_FO_vs_Global_Tabu']['p_holm'], tight=True)}}} \\
\addlinespace[1pt]
\shortstack[l]{{Potts $100$\\[-1pt]$5$s, $n{{=}}6$}} & {any_stack('hard_potts_large__M100', 'HiGHS_Stair', '5')} & {any_stack('hard_potts_large__M100', 'CT_FO_HiGHS', '5')} & {any_stack('hard_potts_large__M100', 'CT_AL_SA', '5')} & {any_stack('hard_potts_large__M100', 'CT_AL_dSB', '5', bold=True)} & {any_stack('hard_potts_large__M100', 'CT_AL_Noisy20_SA', '5')} & {any_stack('hard_potts_large__M100', 'Global_Tabu', '5')} & {any_stack('hard_potts_large__M100', 'Discrete_Move_SA', '5')} & \shortstack[l]{{$9/0/0$\\[-1pt]{fmt_p_tex(ctx['p_pool_cons'], tight=True)}}} \\
\shortstack[l]{{Potts $100$\\[-1pt]$15$s, $n{{=}}6$}} & {any_stack('hard_potts_large__M100', 'HiGHS_Stair', '15')} & {any_stack('hard_potts_large__M100', 'CT_FO_HiGHS', '15', bold=True)} & {any_stack('hard_potts_large__M100', 'CT_AL_SA', '15')} & {any_stack('hard_potts_large__M100', 'CT_AL_dSB', '15')} & {any_stack('hard_potts_large__M100', 'CT_AL_Noisy20_SA', '15')} & {any_stack('hard_potts_large__M100', 'Global_Tabu', '15')} & {any_stack('hard_potts_large__M100', 'Discrete_Move_SA', '15')} & \shortstack[l]{{Parity\\[-1pt]$15$s}} \\
\shortstack[l]{{Potts $150$\\[-1pt]$5$s, $n{{=}}3$}} & {any_stack('hard_potts_large__M150', 'HiGHS_Stair', '5')} & {any_stack('hard_potts_large__M150', 'CT_FO_HiGHS', '5', bold=True)} & {any_stack('hard_potts_large__M150', 'CT_AL_SA', '5')} & --- & --- & {any_stack('hard_potts_large__M150', 'Global_Tabu', '5')} & --- & \shortstack[l]{{Pilot\\[-1pt]$+{ctx['m150_t5_diff']:.1f}$}} \\
\shortstack[l]{{Potts $150$\\[-1pt]$60$s, $n{{=}}3$}} & {any_stack('hard_potts_large__M150', 'HiGHS_Stair', '60', bold=True)} & {any_stack('hard_potts_large__M150', 'CT_FO_HiGHS', '60')} & {any_stack('hard_potts_large__M150', 'CT_AL_SA', '60')} & --- & --- & {any_stack('hard_potts_large__M150', 'Global_Tabu', '60')} & --- & \shortstack[l]{{$60$s\\[-1pt]cross.}} \\
\shortstack[l]{{Hybrid $100$\\[-1pt]$5$s, $n{{=}}5$}} & {any_stack('hybrid_core__M100', 'HiGHS_Stair', '5', bold=True)} & {any_stack('hybrid_core__M100', 'CT_FO_HiGHS', '5', bold=True)} & {any_stack('hybrid_core__M100', 'CT_AL_SA', '5')} & {any_stack('hybrid_core__M100', 'CT_AL_dSB', '5')} & {any_stack('hybrid_core__M100', 'CT_AL_Noisy20_SA', '5')} & {any_stack('hybrid_core__M100', 'Global_Tabu', '5')} & {any_stack('hybrid_core__M100', 'Discrete_Move_SA', '5', bold=True)} & \shortstack[l]{{${ctx['hyb_fix']:.1f}\%$\\[-1pt](${ctx['hyb_prep']:.2f}$s)}} \\
\addlinespace[1pt]
\shortstack[l]{{2D Dom.\\[-1pt]$30{{\times}}4$, $2$s}} & {exp19_stack(s19a_30x4, 'HiGHS_Stair')} & {exp19_stack(s19a_30x4, 'CT2D_FO_HiGHS', bold=True)} & {exp19_stack(s19a_30x4, 'CT2D_AL_SA')} & --- & {exp19_stack(s19a_30x4, 'CT2D_AL_Noisy20_SA')} & {exp19_stack(s19a_30x4, 'Global_Tabu')} & {exp19_stack(s19a_30x4, 'Global_Discrete_SA')} & \shortstack[l]{{${ctx['dom30x4_fix']:.1f}\%$\\[-1pt]fix}} \\
\shortstack[l]{{2D Dom.\\[-1pt]$60{{\times}}8$, $2$s}} & {exp19_stack(s19a_60x8, 'HiGHS_Stair')} & {exp19_stack(s19a_60x8, 'CT2D_FO_HiGHS', bold=True)} & {exp19_stack(s19a_60x8, 'CT2D_AL_SA')} & --- & {exp19_stack(s19a_60x8, 'CT2D_AL_Noisy20_SA')} & {exp19_stack(s19a_60x8, 'Global_Tabu')} & {exp19_stack(s19a_60x8, 'Global_Discrete_SA')} & \shortstack[l]{{$8/0/0$\\[-1pt]vs.\ MIP}} \\
\shortstack[l]{{2D Potts\\[-1pt]$60{{\times}}8$, $2$s}} & {exp19_stack(s19a_potts, 'HiGHS_Stair')} & {exp19_stack(s19a_potts, 'CT2D_FO_HiGHS')} & {exp19_stack(s19a_potts, 'CT2D_AL_SA')} & --- & {exp19_stack(s19a_potts, 'CT2D_AL_Noisy20_SA')} & {exp19_stack(s19a_potts, 'Global_Tabu')} & {exp19_stack(s19a_potts, 'Global_Discrete_SA', bold=True)} & \shortstack[l]{{$0\%$ fix\\[-1pt](Global)}} \\
\bottomrule
\end{{tabular*}}
\par\vspace{{2pt}}
\raggedright\scriptsize
\textsuperscript{{a}}Identical active windows ($W=8$, $m=5$); Tabu column reports window-local Tabu; linear subproblem penalties score ${w10b_m60['Linear_SA']['final_profit']['mean']:.1f}/{w10b_m100['Linear_SA']['final_profit']['mean']:.1f}$ (SA), ${w10b_m60['Linear_dSB']['final_profit']['mean']:.1f}/{w10b_m100['Linear_dSB']['final_profit']['mean']:.1f}$ (dSB), and ${w10b_m60['Linear_Noisy20_SA']['final_profit']['mean']:.1f}/{w10b_m100['Linear_Noisy20_SA']['final_profit']['mean']:.1f}$ (Noisy20), losing $20/0/0$ to \texttt{{Adaptive AL-Window}}.
\end{{table}}"""


def main() -> None:
    args = parse_table_args("Online Supplement Table S4: Full RLT-1 and tournament ledger (Supp. S4).")
    mp = load_suite_json("multiperiod_rlt1", "nbb_and_rlt1_summary.json")
    sh = load_suite_json("multiperiod_rlt1", "rlt1_shields.json")
    win = load_suite_json("windowed_tournament", "anytime_and_ablation.json")
    sp = load_suite_json("windowed_tournament", "spatiotemporal_and_external.json")
    ts = load_suite_json("summary", "track_summary.json")

    for name, obj in (("mp", mp), ("sh", sh), ("win", win), ("sp", sp)):
        assert_dr_q20_tree(obj, name)

    by_cfg = mp["temporal_rlt1_mcap_nob2b"]["by_config"]
    tot_n = 0
    s_rlt, s_mcc, s_nav = 0.0, 0.0, 0.0
    unw_rlt: list[float] = []
    unw_mcc: list[float] = []
    rlt_rows: list[dict[str, Any]] = []
    for ck, plain_lbl, tex_lbl in RLT_CONFIG_ORDER:
        cv = by_cfg[ck]
        cn = sum(int(lv["n"]) for lv in cv.values())
        c_rlt = sum(int(lv["n"]) * float(lv["temporal_rlt1_probe"]["fix_ratio"]["mean"]) for lv in cv.values()) / cn
        c_mcc = sum(int(lv["n"]) * float(lv["mccormick_lp"]["fix_ratio"]["mean"]) for lv in cv.values()) / cn
        c_nav = sum(int(lv["n"]) * float(lv["naive_ferro_qpbo_p"]["fix_ratio"]["mean"]) for lv in cv.values()) / cn
        rlt_rows.append({
            "key": ck,
            "plain_label": plain_lbl,
            "tex_label": tex_lbl,
            "n": cn,
            "rlt1": 100.0 * c_rlt,
            "mcc": 100.0 * c_mcc,
            "nav": 100.0 * c_nav,
        })
        if ck != "NC_potts_mcap_nob2b":
            tot_n += cn
            s_rlt += cn * c_rlt
            s_mcc += cn * c_mcc
            s_nav += cn * c_nav
            for lv in cv.values():
                unw_rlt.append(float(lv["temporal_rlt1_probe"]["fix_ratio"]["mean"]))
                unw_mcc.append(float(lv["mccormick_lp"]["fix_ratio"]["mean"]))

    assert tot_n == 200 and len(unw_rlt) == 16
    rlt_w = 100.0 * s_rlt / tot_n
    mcc_w = 100.0 * s_mcc / tot_n
    nav_w = 100.0 * s_nav / tot_n
    rlt_u = 100.0 * sum(unw_rlt) / len(unw_rlt)
    mcc_u = 100.0 * sum(unw_mcc) / len(unw_mcc)
    assert round(rlt_w, 4) == 86.0964 and round(rlt_u, 4) == 85.5552
    assert round(mcc_w, 4) == 30.9740 and round(mcc_u, 4) == 29.9429
    assert round(nav_w, 4) == 21.5521

    w10b_m60 = win["identical_windows_ablation"]["by_M"]["M60"]["by_solver"]
    w10b_m100 = win["identical_windows_ablation"]["by_M"]["M100"]["by_solver"]
    win_recomp = ts["recomputed_wilcoxon_holm"]["windowed_al_fo"]
    p2b = sh["exp2_fair_windowed_benchmark"]["part2b_summary"]
    w15_t1 = sh["exp2_fair_windowed_benchmark"]["part2b_wilcoxon_holm_by_t"]["t1s"]
    w15_t30 = sh["exp2_fair_windowed_benchmark"]["part2b_wilcoxon_holm_by_t"]["t30s"]
    any_cells = win["anytime_tournament"]["by_cell"]
    p_pool_cons = float(
        win["anytime_tournament"]["hard_potts_pooled_wilcoxon_holm"]["hard_pool_t5s__CT_FO_HiGHS_vs_HiGHS_Stair"]["p_holm"]
    )
    s19a_30x4 = sp["exp19a_2d_spatiotemporal"]["summary_dom_30x4_t2s"]["solvers"]
    s19a_60x8 = sp["exp19a_2d_spatiotemporal"]["summary_dom_60x8_t2s"]["solvers"]
    s19a_potts = sp["exp19a_2d_spatiotemporal"]["summary_potts_60x8_t2s"]["solvers"]
    m150_t5_diff = (
        float(any_cells["hard_potts_large__M150"]["by_method"]["CT_FO_HiGHS"]["by_t"]["5"]["profit_feas_only"]["mean"])
        - float(any_cells["hard_potts_large__M150"]["by_method"]["HiGHS_Stair"]["by_t"]["5"]["profit_feas_only"]["mean"])
    )

    assert round(float(w10b_m60["FO_HiGHS"]["final_profit"]["mean"]), 1) == 1512.8
    assert round(float(w10b_m100["FO_HiGHS"]["final_profit"]["mean"]), 1) == 2535.4
    assert round(float(any_cells["hard_potts_large__M100"]["by_method"]["CT_AL_dSB"]["by_t"]["5"]["profit_feas_only"]["mean"]), 2) == 2438.01

    ctx = {
        "rlt_rows": rlt_rows,
        "rlt_w": rlt_w,
        "mcc_w": mcc_w,
        "nav_w": nav_w,
        "rlt_u": rlt_u,
        "mcc_u": mcc_u,
        "w10b_m60": w10b_m60,
        "w10b_m100": w10b_m100,
        "win_recomp": win_recomp,
        "p2b": p2b,
        "w15_t1": w15_t1,
        "w15_t30": w15_t30,
        "any_cells": any_cells,
        "p_pool_cons": p_pool_cons,
        "m150_t5_diff": m150_t5_diff,
        "hyb_fix": 100.0 * float(any_cells["hybrid_core__M100"]["stage1_fix_ratio"]["mean"]),
        "hyb_prep": float(any_cells["hybrid_core__M100"]["stage1_prep_s"]["mean"]),
        "dom30x4_fix": 100.0 * float(sp["exp19a_2d_spatiotemporal"]["summary_dom_30x4_t2s"]["p1_fix_ratio"]["mean"]),
        "s19a_30x4": s19a_30x4,
        "s19a_60x8": s19a_60x8,
        "s19a_potts": s19a_potts,
    }

    if args.latex:
        print(render_latex(ctx))
        return

    print("[Panel A: Per-Configuration Temporal RLT-1 Persistence Breakdown (Monthly-Cap Only, lambda_menu in {0,1,3,6})]")
    hdr_a = f"{'Configuration':<34}  {'n':>8}  {'Temp RLT-1':>10}  {'McCormick':>10}  {'Naive QPBO':>10}  {'RLT1 vs McC':>11}"
    print(hdr_a)
    print("-" * len(hdr_a))
    for row in rlt_rows:
        print(
            f"{row['plain_label']:<34}  {row['n']:>8}  {row['rlt1']:>9.2f}%  "
            f"{row['mcc']:>9.2f}%  {row['nav']:>9.2f}%  {row['rlt1'] - row['mcc']:>+8.2f} pp"
        )
    print("-" * len(hdr_a))
    print(
        f"{'Dominicks weighted mean (primary)':<34}  {'200':>8}  {rlt_w:>9.2f}%  "
        f"{mcc_w:>9.2f}%  {nav_w:>9.2f}%  {rlt_w - mcc_w:>+8.2f} pp"
    )
    print(
        f"{'Dominicks unweighted macro-mean':<34}  {'16 cells':>8}  {rlt_u:>9.2f}%  "
        f"{mcc_u:>9.2f}%  {'---':>10}  {rlt_u - mcc_u:>+8.2f} pp"
    )

    print("\n[Panel B: Full Tournament Ledger (mean+-SD (best); K=4, m=5)]")
    hdr_b = (
        f"{'Suite (t, n)':<22}  {'HiGHS Stair':>21}  {'CT/2D FO':>21}  {'CT/2D AL-SA':>21}  "
        f"{'CT AL-dSB':>21}  {'CT/2D AL-N20':>21}  {'Global Tabu':>21}  {'Discrete SA':>21}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))

    def _p_row(label: str, hs: str, fo: str, sa: str, dsb: str, n20: str, tb: str, dsa: str) -> None:
        print(f"{label:<22}  {hs:>21}  {fo:>21}  {sa:>21}  {dsb:>21}  {n20:>21}  {tb:>21}  {dsa:>21}")

    for lbl, d_sol in [("Id. win. 60 (n=10)", w10b_m60), ("Id. win. 100 (n=10)", w10b_m100)]:
        _p_row(
            lbl,
            "---",
            _cell_stack_plain(d_sol["FO_HiGHS"]["final_profit"]["mean"], d_sol["FO_HiGHS"]["final_profit"]["std"], d_sol["FO_HiGHS"]["final_profit"]["best"]),
            _cell_stack_plain(d_sol["AL_SA"]["final_profit"]["mean"], d_sol["AL_SA"]["final_profit"]["std"], d_sol["AL_SA"]["final_profit"]["best"]),
            _cell_stack_plain(d_sol["AL_dSB"]["final_profit"]["mean"], d_sol["AL_dSB"]["final_profit"]["std"], d_sol["AL_dSB"]["final_profit"]["best"]),
            _cell_stack_plain(d_sol["AL_Noisy20_SA"]["final_profit"]["mean"], d_sol["AL_Noisy20_SA"]["final_profit"]["std"], d_sol["AL_Noisy20_SA"]["final_profit"]["best"]),
            _cell_stack_plain(d_sol["Win_Tabu"]["final_profit"]["mean"], d_sol["Win_Tabu"]["final_profit"]["std"], None),
            "---",
        )

    for tk in ("1", "5", "30"):
        _p_row(
            f"Potts 60 ({tk}s, n=12)",
            _cell_stack_plain(p2b["HiGHS_Stair"]["by_t"][tk]["profit_if_feas"]["mean"], p2b["HiGHS_Stair"]["by_t"][tk]["profit_if_feas"]["std"], p2b["HiGHS_Stair"]["by_t"][tk]["profit_if_feas"]["max"]),
            _cell_stack_plain(p2b["CT_FO_HiGHS"]["by_t"][tk]["profit_if_feas"]["mean"], p2b["CT_FO_HiGHS"]["by_t"][tk]["profit_if_feas"]["std"], p2b["CT_FO_HiGHS"]["by_t"][tk]["profit_if_feas"]["max"]),
            _cell_stack_plain(p2b["CT_AL_SA"]["by_t"][tk]["profit_if_feas"]["mean"], p2b["CT_AL_SA"]["by_t"][tk]["profit_if_feas"]["std"], p2b["CT_AL_SA"]["by_t"][tk]["profit_if_feas"]["max"]),
            "---",
            "---",
            _cell_stack_plain(p2b["Global_Tabu"]["by_t"][tk]["profit_if_feas"]["mean"], p2b["Global_Tabu"]["by_t"][tk]["profit_if_feas"]["std"], p2b["Global_Tabu"]["by_t"][tk]["profit_if_feas"]["max"]),
            _cell_stack_plain(p2b["Global_SA"]["by_t"][tk]["profit_if_feas"]["mean"], p2b["Global_SA"]["by_t"][tk]["profit_if_feas"]["std"], p2b["Global_SA"]["by_t"][tk]["profit_if_feas"]["max"]),
        )

    def _any_p(ck: str, m: str, tk: str) -> str:
        bm = any_cells[ck]["by_method"]
        if m not in bm:
            return "---"
        pf = bm[m]["by_t"][tk]["profit_feas_only"]
        return _cell_stack_plain(pf["mean"], pf["std"], pf["best"])

    for lbl, ck, tk in [
        ("Potts 100 (5s, n=6)", "hard_potts_large__M100", "5"),
        ("Potts 100 (15s, n=6)", "hard_potts_large__M100", "15"),
        ("Potts 150 (5s, n=3)", "hard_potts_large__M150", "5"),
        ("Potts 150 (60s, n=3)", "hard_potts_large__M150", "60"),
        ("Hybrid 100 (5s, n=5)", "hybrid_core__M100", "5"),
    ]:
        _p_row(
            lbl,
            _any_p(ck, "HiGHS_Stair", tk),
            _any_p(ck, "CT_FO_HiGHS", tk),
            _any_p(ck, "CT_AL_SA", tk),
            _any_p(ck, "CT_AL_dSB", tk),
            _any_p(ck, "CT_AL_Noisy20_SA", tk),
            _any_p(ck, "Global_Tabu", tk),
            _any_p(ck, "Discrete_Move_SA", tk),
        )

    def _e19_p(sd: dict[str, Any], m: str) -> str:
        sv = sd[m]
        if sv["feas_rate"] == 0.0 or sv["profit_if_feas"]["mean"] is None:
            return f"0/{int(sv['profit_all_zero_if_infeas']['n'])} feas"
        pf = sv["profit_if_feas"]
        return _cell_stack_plain(pf["mean"], pf["std"], pf["max"])

    for lbl, sd in [
        ("2D Dom. 30x4 (2s)", s19a_30x4),
        ("2D Dom. 60x8 (2s)", s19a_60x8),
        ("2D Potts 60x8 (2s)", s19a_potts),
    ]:
        _p_row(
            lbl,
            _e19_p(sd, "HiGHS_Stair"),
            _e19_p(sd, "CT2D_FO_HiGHS"),
            _e19_p(sd, "CT2D_AL_SA"),
            "---",
            _e19_p(sd, "CT2D_AL_Noisy20_SA"),
            _e19_p(sd, "Global_Tabu"),
            _e19_p(sd, "Global_Discrete_SA"),
        )
    print(
        f"\nId. win. AL>Lin p_Holm={fmt_p_plain(win_recomp['ablation_profit:AL_SA_vs_Linear_SA']['p_holm'])}, "
        f"CT>RB p_Holm={fmt_p_plain(win_recomp['ablation_profit:FO_HiGHS_CT_vs_RB_ctrl']['p_holm'])}."
    )


if __name__ == "__main__":
    main()
