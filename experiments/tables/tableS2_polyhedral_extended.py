"""Online Supplement Table S2: Extended polyhedral relaxation diagnostics accompanying
Main Text Table 3 (Online Supplement Sec. S4): best/median gaps and exact paired W/T/L
counts for K=8 regimes (Panel A) and per-rank Wilcoxon-Holm statistics across r=1..7
(Panel B; n=15/rank, 0/210 dual-bound violations within solver tolerances).

Usage:
    python -I experiments/tables/tableS2_polyhedral_extended.py
    python -I experiments/tables/tableS2_polyhedral_extended.py --latex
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
    load_suite_json,
    parse_table_args,
    zero_clamp,
)


def render_latex(
    k8_regimes: dict[str, Any],
    recomp: dict[str, Any],
    raw_wh: dict[str, Any],
    c17: dict[str, Any],
) -> str:
    def s2a_row(key: str, label: str, r_str: str, w_obj: dict[str, Any] | None, flip_wtl: bool = False) -> str:
        rv = k8_regimes[key]
        s1_b = zero_clamp(max(0.0, rv["gap_stair1_pct"]["min"]), 2)
        s1_med = zero_clamp(rv["gap_stair1_pct"]["median"], 2)
        st_b = zero_clamp(max(0.0, rv["gap_sdp_tri_pct"]["min"]), 2)
        st_med = zero_clamp(rv["gap_sdp_tri_pct"]["median"], 2)
        if w_obj is None:
            wtl_s, pr_s, ph_s = "Exact", "---", "---"
        else:
            if flip_wtl:
                wtl_s = f"SDP {w_obj['losses']}/{w_obj['ties']}/{w_obj['wins']}"
            else:
                wtl_s = f"S1 {w_obj['wins']}/{w_obj['ties']}/{w_obj['losses']}"
            pr_s = fmt_p_tex(w_obj["p_raw"], tight=True)
            ph_s = fmt_p_tex(w_obj["p_holm"], tight=True)
        return (
            f"{label} & ${r_str}$ & ${s1_b:.2f}$ & ${s1_med:.2f}$ & ${st_b:.2f}$ & ${st_med:.2f}$ & "
            f"{wtl_s} & {pr_s} & {ph_s} \\\\"
        )

    p_potts_m0 = recomp["K8_potts_mixed_m0:SDP_TRI_minus_Stair1_gap_pct"]
    p_potts_m5 = recomp["K8_potts_mixed_m5:SDP_TRI_minus_Stair1_gap_pct"]
    p_thr_m0 = raw_wh["K8_threshold_mixed_m0:SDP_TRI_minus_Stair1_gap"]
    p_thr_m5 = recomp["K8_threshold_mixed_m5:SDP_TRI_minus_Stair1_gap_pct"]

    s2a_rows = "\n".join([
        s2a_row("K8_potts_mixed_m0", "Potts ($0$)", "7", p_potts_m0),
        s2a_row("K8_potts_mixed_m5", "Potts ($5$)", "7", p_potts_m5),
        s2a_row("K8_threshold_mixed_m0", "Thresh.\\ ($0$)", "2", p_thr_m0),
        s2a_row("K8_threshold_mixed_m5", "Thresh.\\ ($5$)", "2", p_thr_m5, flip_wtl=True),
        s2a_row("K8_NC_bilinear_cannib_m0", "Bilin.\\ ($0$)", "1", None),
    ])

    m0_ranks = {int(r["rank_cent"]): r for r in c17["summary_by_m"]["m0"]["by_rank"]}
    w17 = c17["wilcoxon_holm"]
    max_viol_sdp = float(c17["max_bound_viol_abs"]["sdp_tri"])
    max_viol_s1 = float(c17["max_bound_viol_abs"]["stair1"])

    s2b_rows = "\n".join(
        f"$r={rk}$ & ${zero_clamp(m0_ranks[rk]['gap_stair0_mean'], 2):.2f}$ & "
        f"${zero_clamp(m0_ranks[rk]['gap_sdp_mean'], 2):.2f}$ & "
        f"${w17[f'm0_r{rk}_S1_vs_SDPTRI']['wins']}/{w17[f'm0_r{rk}_S1_vs_SDPTRI']['ties']}/{w17[f'm0_r{rk}_S1_vs_SDPTRI']['losses']}$ & "
        f"{fmt_p_tex(w17[f'm0_r{rk}_S1_vs_SDPTRI']['p_raw'], tight=True)} & "
        f"{fmt_p_tex(w17[f'm0_r{rk}_S1_vs_SDPTRI']['p_holm'], tight=True)} & "
        f"${w17[f'm5_r{rk}_S1_vs_SDPTRI']['wins']}/{w17[f'm5_r{rk}_S1_vs_SDPTRI']['ties']}/{w17[f'm5_r{rk}_S1_vs_SDPTRI']['losses']}$ & "
        f"{fmt_p_tex(w17[f'm5_r{rk}_S1_vs_SDPTRI']['p_raw'], tight=True)} & "
        f"{fmt_p_tex(w17[f'm5_r{rk}_S1_vs_SDPTRI']['p_holm'], tight=True)} \\\\"
        for rk in range(1, 8)
    )

    return rf"""\begin{{table}}[tbp]
\centering
\caption{{Extended polyhedral relaxation diagnostics accompanying main text Table~3: best/median gaps and exact paired W/T/L counts for $K=8$ regimes (Panel~A) and per-rank Wilcoxon--Holm statistics across $r=1..7$ (Panel~B; $n=15$/rank, $0/210$ dual-bound violations within solver tolerances).}}
\label{{tab:s2}}
\scriptsize
\setlength{{\tabcolsep}}{{2.6pt}}
\renewcommand{{\arraystretch}}{{1.08}}

\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c c c c @{{}}}}
\toprule
\multicolumn{{9}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{\textbf{{Panel A: $K=8$ Relaxation Hierarchy Extended Quantiles \& Paired W/T/L ($n=30$/regime; gaps in \%)}}}} \\
\midrule
\textbf{{Regime ($m$)}} & $r$ & \textbf{{S1 Best}} & \textbf{{S1 Med.}} & \textbf{{SDP+TRI Best}} & \textbf{{SDP+TRI Med.}} & \textbf{{W/T/L}} & $p_{{\mathrm{{raw}}}}$ & $\pHolm$ \\
\midrule
{s2a_rows}
\bottomrule
\end{{tabular*}}

\vspace{{4pt}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c c c c @{{}}}}
\toprule
\multicolumn{{9}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{\textbf{{Panel B: Per-Rank Centered-Rank Sweep Diagnostics ($M=8, K=8, n=15$/rank; S1 vs.\ SDP+TRI W/T/L)}}}} \\
\midrule
\textbf{{Rank}} & \textbf{{$m=0$ S0}} & \textbf{{$m=0$ SDP}} & \textbf{{$m=0$ W/T/L}} & \textbf{{$m=0$ $p_{{\mathrm{{raw}}}}$}} & \textbf{{$m=0$ $\pHolm$}} & \textbf{{$m=5$ W/T/L}} & \textbf{{$m=5$ $p_{{\mathrm{{raw}}}}$}} & \textbf{{$m=5$ $\pHolm$}} \\
\midrule
{s2b_rows}
\bottomrule
\end{{tabular*}}
\par\vspace{{2pt}}
\raggedright\scriptsize
In Panel~B, $m=0$ Stair-0 and SDP columns report mean root gaps (\%); W/T/L counts \texttt{{Stair-1}} wins/ties/losses against \texttt{{SDP+TRI}}. Pooled low-rank ($r\in\{{1,2\}}$) and high-rank ($r\in\{{5..7\}}$) Holm-corrected tests appear in main text Table~3 Panel~B. Clarabel maximum conic tolerance is $\max\abs{{\Delta}}={max_viol_sdp:.5f}$ vs.\ ${fmt_p_math(max_viol_s1)}$ for \texttt{{Stair-1}}.
\end{{table}}"""


def main() -> None:
    args = parse_table_args("Online Supplement Table S2: Extended polyhedral diagnostics (Supp. S4).")
    k8_sum = load_suite_json("polyhedral_crossover", "k8_and_qcr_summary.json")
    rc = load_suite_json("polyhedral_crossover", "rank_crossover_and_rlt1.json")
    ts = load_suite_json("summary", "track_summary.json")

    k8_regimes = k8_sum["k8_crossover"]["by_regime"]
    raw_wh = k8_sum["k8_crossover"]["wilcoxon_holm"]
    recomp = ts["recomputed_wilcoxon_holm"]["k8_ma500_qcr"]
    c17 = rc["exp_17c_polyhedral_rank_crossover"]

    assert len(k8_regimes) == 5
    assert int(c17["total_bound_violations"]) == 0
    assert int(c17["n_total_instances"]) == 210
    p_potts_m0 = recomp["K8_potts_mixed_m0:SDP_TRI_minus_Stair1_gap_pct"]
    p_potts_m5 = recomp["K8_potts_mixed_m5:SDP_TRI_minus_Stair1_gap_pct"]
    p_thr_m0 = raw_wh["K8_threshold_mixed_m0:SDP_TRI_minus_Stair1_gap"]
    p_thr_m5 = recomp["K8_threshold_mixed_m5:SDP_TRI_minus_Stair1_gap_pct"]
    assert (p_potts_m0["wins"], p_potts_m0["losses"]) == (21, 9)
    assert (p_potts_m5["wins"], p_potts_m5["losses"]) == (25, 5)
    assert (p_thr_m5["losses"], p_thr_m5["wins"]) == (24, 6)

    w17 = c17["wilcoxon_holm"]
    assert w17["m0_r2_S1_vs_SDPTRI"]["losses"] == 15
    assert w17["m0_r7_S1_vs_SDPTRI"]["wins"] == 14

    if args.latex:
        print(render_latex(k8_regimes, recomp, raw_wh, c17))
        return

    print("[Panel A: K=8 Relaxation Hierarchy Extended Quantiles & Paired W/T/L (n=30/regime; gaps in %)]")
    hdr_a = (
        f"{'Regime (m)':<14}  {'r':>1}  {'S1 Best':>7}  {'S1 Med.':>7}  "
        f"{'SDP Best':>8}  {'SDP Med.':>8}  {'W/T/L':<12}  {'p_raw':>10}  {'p_Holm':>10}"
    )
    print(hdr_a)
    print("-" * len(hdr_a))
    for key, label, r_str, w_obj, flip in [
        ("K8_potts_mixed_m0", "Potts (0)", "7", p_potts_m0, False),
        ("K8_potts_mixed_m5", "Potts (5)", "7", p_potts_m5, False),
        ("K8_threshold_mixed_m0", "Thresh. (0)", "2", p_thr_m0, False),
        ("K8_threshold_mixed_m5", "Thresh. (5)", "2", p_thr_m5, True),
        ("K8_NC_bilinear_cannib_m0", "Bilin. (0)", "1", None, False),
    ]:
        rv = k8_regimes[key]
        s1_b = zero_clamp(max(0.0, rv["gap_stair1_pct"]["min"]), 2)
        s1_m = zero_clamp(rv["gap_stair1_pct"]["median"], 2)
        st_b = zero_clamp(max(0.0, rv["gap_sdp_tri_pct"]["min"]), 2)
        st_m = zero_clamp(rv["gap_sdp_tri_pct"]["median"], 2)
        if w_obj is None:
            wtl_s, pr_s, ph_s = "Exact", "---", "---"
        else:
            wtl_s = (
                f"SDP {w_obj['losses']}/{w_obj['ties']}/{w_obj['wins']}"
                if flip
                else f"S1 {w_obj['wins']}/{w_obj['ties']}/{w_obj['losses']}"
            )
            pr_s = fmt_p_plain(w_obj["p_raw"])
            ph_s = fmt_p_plain(w_obj["p_holm"])
        print(
            f"{label:<14}  {r_str:>1}  {s1_b:7.2f}  {s1_m:7.2f}  "
            f"{st_b:8.2f}  {st_m:8.2f}  {wtl_s:<12}  {pr_s:>10}  {ph_s:>10}"
        )

    print("\n[Panel B: Per-Rank Centered-Rank Sweep Diagnostics (M=8, K=8, n=15/rank; S1 vs. SDP+TRI W/T/L)]")
    hdr_b = (
        f"{'Rank':<5}  {'m=0 S0':>6}  {'m=0 SDP':>7}  {'m=0 W/T/L':>9}  {'m=0 p_raw':>10}  "
        f"{'m=0 p_Holm':>10}  {'m=5 W/T/L':>9}  {'m=5 p_raw':>10}  {'m=5 p_Holm':>10}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))
    m0_ranks = {int(r["rank_cent"]): r for r in c17["summary_by_m"]["m0"]["by_rank"]}
    for rk in range(1, 8):
        r0 = m0_ranks[rk]
        w0 = w17[f"m0_r{rk}_S1_vs_SDPTRI"]
        w5 = w17[f"m5_r{rk}_S1_vs_SDPTRI"]
        wtl0 = f"{w0['wins']}/{w0['ties']}/{w0['losses']}"
        wtl5 = f"{w5['wins']}/{w5['ties']}/{w5['losses']}"
        print(
            f"r={rk:<3}  {zero_clamp(r0['gap_stair0_mean'], 2):6.2f}  "
            f"{zero_clamp(r0['gap_sdp_mean'], 2):7.2f}  {wtl0:>9}  "
            f"{fmt_p_plain(w0['p_raw']):>10}  {fmt_p_plain(w0['p_holm']):>10}  "
            f"{wtl5:>9}  {fmt_p_plain(w5['p_raw']):>10}  {fmt_p_plain(w5['p_holm']):>10}"
        )


if __name__ == "__main__":
    main()
