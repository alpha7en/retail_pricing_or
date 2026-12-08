"""Online Supplement Table S3: Dual-valid QCR and spectral Eigen-OA evaluation across
100 binary pricing instances (Online Supplement Sec. S3; 0/100 SDP lower-bound violations,
54/100 instances where Eigen-OA improves the SDP dual bound at iteration 1).

Usage:
    python -I experiments/tables/tableS3_qcr_eigen_oa.py
    python -I experiments/tables/tableS3_qcr_eigen_oa.py --latex
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    fmt_p_math,
    fmt_p_plain,
    fmt_p_tex,
    fmt_pm_plain,
    load_suite_json,
    parse_table_args,
    zero_clamp,
)


def _qcr_gap_stack_tex(d_obj: dict[str, Any], method: str) -> str:
    s = d_obj["overall_safe_gap"][method]
    m = zero_clamp(s["mean"], dec=4)
    sd = zero_clamp(s["std"], dec=4)
    b = zero_clamp(max(0.0, s["min"]), dec=4)
    return rf"\shortstack{{${m:.4f}{{\pm}}{sd:.4f}$\\[-1pt]({b:.4f})}}"


def render_latex(
    qcr_t01: dict[str, Any],
    qcr_t04: dict[str, Any],
    qcr_wh: dict[str, Any],
    recomp: dict[str, Any],
    oa_t01: int,
    oa_t04: int,
) -> str:
    t_sdp_t01 = [float(c["qcr_t_sdp"]["mean"]) for c in qcr_t01["by_cell"].values()]
    t_sdp_t04 = [float(c["qcr_t_sdp"]["mean"]) for c in qcr_t04["by_cell"].values()]
    t01_tabu = zero_clamp(qcr_t01["overall_safe_gap"]["Tabu_Swap"]["mean"], dec=4)
    t01_swap = zero_clamp(qcr_t01["overall_safe_gap"]["Swap_SA"]["mean"], dec=4)
    t04_tabu = zero_clamp(qcr_t04["overall_safe_gap"]["Tabu"]["mean"], dec=4)
    t04_swap = zero_clamp(qcr_t04["overall_safe_gap"]["Swap_SA"]["mean"], dec=4)

    p_t01_h = qcr_wh["track01:HiGHS_minus_QCR_EigenOA_safe_gap"]
    p_t01_tabu = qcr_wh["track01:TabuSwap_minus_QCR_EigenOA_safe_gap"]
    p_t01_swap = qcr_wh["track01:SwapSA_minus_QCR_EigenOA_safe_gap"]
    p_t04_h_int = qcr_wh["track04:HiGHS_minus_QCR_EigenOA_safe_gap"]
    p_t04_t_int = qcr_wh["track04:Tabu_minus_QCR_EigenOA_safe_gap"]
    p_t04_s_int = qcr_wh["track04:SwapSA_minus_QCR_EigenOA_safe_gap"]
    p_t04_h = recomp["QCR_t04_safe_gap:QCR_EigenOA_vs_HiGHS"]
    p_t04_t = recomp["QCR_t04_safe_gap:QCR_EigenOA_vs_Tabu"]

    t01_hs_m = zero_clamp(qcr_t01["overall_safe_gap"]["HiGHS_McCormick_30s"]["mean"], 4)
    t01_hs_s = zero_clamp(qcr_t01["overall_safe_gap"]["HiGHS_McCormick_30s"]["std"], 4)
    t04_hs_m = zero_clamp(qcr_t04["overall_safe_gap"]["HiGHS_McCormick_30s"]["mean"], 4)
    t04_hs_s = zero_clamp(qcr_t04["overall_safe_gap"]["HiGHS_McCormick_30s"]["std"], 4)

    return rf"""\begin{{table}}[tbp]
\centering
\caption{{Dual-valid QCR and spectral \texttt{{Eigen-OA}} evaluation across $100$ binary pricing instances ($0/100$ SDP lower-bound violations; $54/100$ instances where \texttt{{Eigen-OA}} improves the SDP dual bound at iteration~1 while tying \texttt{{SDP+RR}} $0/100$ on primal profit). Safe normalized gaps in $[0,1]$ report $\text{{mean}}\pm\text{{SD}}$ with $(\text{{best}})$ underneath.}}
\label{{tab:s3}}
\scriptsize
\setlength{{\tabcolsep}}{{2.6pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c c l @{{}}}}
\toprule
\textbf{{Benchmark Family}} & $n$ & \shortstack{{\textbf{{SDP+RR}}\\[-1pt](best)}} & \shortstack{{\textbf{{Eigen-OA}}\\[-1pt](best)}} & \shortstack{{\textbf{{HiGHS}}\\[-1pt]McC 30s}} & \shortstack{{\textbf{{Tabu /}}\\[-1pt]\textbf{{Swap-SA}}}} & \shortstack{{\textbf{{OA it.1;}}\\[-1pt]$t_{{\mathrm{{SDP}}}}$ (s)}} & \textbf{{$\pHolm$ Note}} \\
\midrule
\shortstack[l]{{Dense card.\\[-1pt]($n\in\{{60,80\}}, d=0.50$)}} & ${qcr_t01['n_total']}$ & {_qcr_gap_stack_tex(qcr_t01, 'QCR_SDP_RR')} & {_qcr_gap_stack_tex(qcr_t01, 'QCR_EigenOA')} & ${t01_hs_m:.4f}{{\pm}}{t01_hs_s:.4f}$ & \shortstack{{${t01_tabu:.4f}/$\\[-1pt]${t01_swap:.4f}$}} & \shortstack{{${oa_t01}/40$;\\[-1pt]${min(t_sdp_t01):.1f}\text{{--}}{max(t_sdp_t01):.1f}$}} & HiGHS {fmt_p_tex(p_t01_h['p_holm'])}\textsuperscript{{a}} \\
\addlinespace[2pt]
\shortstack[l]{{Sparse multi.\\[-1pt]($n\in\{{40..80\}}, m\in\{{5,8\}}$)}} & ${qcr_t04['n_total']}$ & {_qcr_gap_stack_tex(qcr_t04, 'QCR_SDP_RR')} & {_qcr_gap_stack_tex(qcr_t04, 'QCR_EigenOA')} & ${t04_hs_m:.4f}{{\pm}}{t04_hs_s:.4f}$ & \shortstack{{${t04_tabu:.4f}/$\\[-1pt]${t04_swap:.4f}$}} & \shortstack{{${oa_t04}/60$;\\[-1pt]${min(t_sdp_t04):.2f}\text{{--}}{max(t_sdp_t04):.1f}$}} & \shortstack[l]{{HiGHS {fmt_p_tex(p_t04_h['p_holm'])}\textsuperscript{{b}};\\[-1pt]Tabu {fmt_p_tex(p_t04_t['p_holm'])}\textsuperscript{{b}}}} \\
\bottomrule
\end{{tabular*}}
\par\vspace{{2pt}}
\raggedright\scriptsize
\textsuperscript{{a}}Internal $7$-test QCR Holm--Bonferroni family: Dense QCR vs.\ HiGHS $\pHolm={fmt_p_math(p_t01_h['p_holm'])}$ ($32/3/5$), vs.\ Tabu $\pHolm={fmt_p_math(p_t01_tabu['p_holm'])}$, vs.\ Swap-SA $\pHolm={fmt_p_math(p_t01_swap['p_holm'])}$; within the same QCR family, Sparse QCR vs.\ HiGHS is $\pHolm={fmt_p_math(p_t04_h_int['p_holm'])}$, vs.\ Tabu $\pHolm={fmt_p_math(p_t04_t_int['p_holm'])}$, vs.\ Swap-SA $\pHolm={fmt_p_math(p_t04_s_int['p_holm'])}$.
\textsuperscript{{b}}Cross-suite $7$-test Holm--Bonferroni family shared with main text Table~3 Panel~A and Table~5.
\end{{table}}"""


def main() -> None:
    args = parse_table_args("Online Supplement Table S3: Dual-valid QCR and Eigen-OA (Supp. S3).")
    k8_sum = load_suite_json("polyhedral_crossover", "k8_and_qcr_summary.json")
    ts = load_suite_json("summary", "track_summary.json")

    qh = k8_sum["qcr_and_highs_wall"]
    qcr_t01 = qh["qcr_track01"]
    qcr_t04 = qh["qcr_track04"]
    qcr_wh = qh["qcr_wilcoxon_holm"]
    recomp = ts["recomputed_wilcoxon_holm"]["k8_ma500_qcr"]

    oa_t01 = sum(int(c["oa_broke_sdp_at_iter1_count"]) for c in qcr_t01["by_cell"].values())
    oa_t04 = sum(int(c["oa_broke_sdp_at_iter1_count"]) for c in qcr_t04["by_cell"].values())
    assert int(qcr_t01["n_total"]) == 40 and int(qcr_t04["n_total"]) == 60
    assert oa_t01 == 19 and oa_t04 == 35 and oa_t01 + oa_t04 == 54
    assert round(zero_clamp(qcr_t01["overall_safe_gap"]["Tabu_Swap"]["mean"], 4), 4) == 0.0
    assert round(zero_clamp(qcr_t01["overall_safe_gap"]["Swap_SA"]["mean"], 4), 4) == 0.0008
    assert round(zero_clamp(qcr_t04["overall_safe_gap"]["Tabu"]["mean"], 4), 4) == 0.0013
    assert round(zero_clamp(qcr_t04["overall_safe_gap"]["Swap_SA"]["mean"], 4), 4) == 0.0066

    if args.latex:
        print(render_latex(qcr_t01, qcr_t04, qcr_wh, recomp, oa_t01, oa_t04))
        return

    hdr = (
        f"{'Benchmark Family':<37}  {'n':>3}  {'SDP+RR (best)':>23}  {'Eigen-OA (best)':>23}  "
        f"{'HiGHS McC 30s':>14}  {'Tabu/Swap-SA':>13}  {'OA it1; t_SDP':>18}  {'p_Holm'}"
    )
    print(hdr)
    print("-" * (len(hdr) + 22))

    def _fmt_row(label: str, d_obj: dict[str, Any], tabu_k: str, oa_cnt: int, note: str, t_dec: int) -> None:
        rr = d_obj["overall_safe_gap"]["QCR_SDP_RR"]
        oa = d_obj["overall_safe_gap"]["QCR_EigenOA"]
        hs = d_obj["overall_safe_gap"]["HiGHS_McCormick_30s"]
        tb = zero_clamp(d_obj["overall_safe_gap"][tabu_k]["mean"], 4)
        sw = zero_clamp(d_obj["overall_safe_gap"]["Swap_SA"]["mean"], 4)
        ts_vals = [float(c["qcr_t_sdp"]["mean"]) for c in d_obj["by_cell"].values()]
        rr_s = f"{fmt_pm_plain(rr['mean'], rr['std'], 4)} ({zero_clamp(max(0.0, rr['min']), 4):.4f})"
        oa_s = f"{fmt_pm_plain(oa['mean'], oa['std'], 4)} ({zero_clamp(max(0.0, oa['min']), 4):.4f})"
        hs_s = fmt_pm_plain(hs["mean"], hs["std"], 4)
        ts_s = f"{oa_cnt}/{d_obj['n_total']}; {min(ts_vals):.{t_dec}f}-{max(ts_vals):.1f}s"
        tb_s = f"{tb:.4f}/{sw:.4f}"
        print(f"{label:<37}  {d_obj['n_total']:>3}  {rr_s:>23}  {oa_s:>23}  {hs_s:>14}  {tb_s:>13}  {ts_s:>18}  {note}")

    _fmt_row(
        "Dense card. (n in {60,80}, d=0.5)",
        qcr_t01,
        "Tabu_Swap",
        oa_t01,
        f"HiGHS {fmt_p_plain(qcr_wh['track01:HiGHS_minus_QCR_EigenOA_safe_gap']['p_holm'])}",
        1,
    )
    _fmt_row(
        "Sparse multi. (n in {40..80}, m=5,8)",
        qcr_t04,
        "Tabu",
        oa_t04,
        f"HiGHS {fmt_p_plain(recomp['QCR_t04_safe_gap:QCR_EigenOA_vs_HiGHS']['p_holm'])}; "
        f"Tabu {fmt_p_plain(recomp['QCR_t04_safe_gap:QCR_EigenOA_vs_Tabu']['p_holm'])}",
        2,
    )
    print(f"\nTotal instances: {qcr_t01['n_total'] + qcr_t04['n_total']}; OA improved SDP dual at iter 1 on {oa_t01 + oa_t04}/100 instances.")


if __name__ == "__main__":
    main()
