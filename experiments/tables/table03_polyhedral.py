"""Table 3: Polyhedral relaxation hierarchy at K=8 (Panel A, n=30 seeds/regime, 0/150
valid-bound violations; Sec. 4.1) and controlled fixed-Frobenius centered-rank crossover
sweep (Panel B, r=1..7, 210 instances, 0/210 violations within solver tolerances; Sec. 4.2).

Usage:
    python -I experiments/tables/table03_polyhedral.py
    python -I experiments/tables/table03_polyhedral.py --latex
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
    fmt_pm_tex,
    load_suite_json,
    parse_table_args,
)


def render_latex(
    k8_regimes: dict[str, Any],
    recomp: dict[str, Any],
    raw_wh: dict[str, Any],
    c17: dict[str, Any],
) -> str:
    def panel_a_row(key: str, label: str, r_str: str, p_str: str, invalid_cb: bool) -> str:
        rv = k8_regimes[key]
        oh = fmt_pm_tex(rv["gap_oh_mccormick_pct"]["mean"], rv["gap_oh_mccormick_pct"]["std"], dec=2, tight=True)
        s0 = fmt_pm_tex(rv["gap_stair0_pct"]["mean"], rv["gap_stair0_pct"]["std"], dec=2, tight=True)
        s1_bold = key in ("K8_potts_mixed_m0", "K8_potts_mixed_m5")
        st_bold = key == "K8_threshold_mixed_m5"
        s1 = fmt_pm_tex(rv["gap_stair1_pct"]["mean"], rv["gap_stair1_pct"]["std"], dec=2, tight=True, bold=s1_bold)
        sdp = fmt_pm_tex(rv["gap_sdp_pct"]["mean"], rv["gap_sdp_pct"]["std"], dec=2, tight=True)
        st = fmt_pm_tex(rv["gap_sdp_tri_pct"]["mean"], rv["gap_sdp_tri_pct"]["std"], dec=2, tight=True, bold=st_bold)
        cb = fmt_pm_tex(rv["cb_decoded_regret_pct"]["mean"], rv["cb_decoded_regret_pct"]["std"], dec=2, tight=True)
        if invalid_cb:
            cb += r"\textsuperscript{$\dagger$}"
        ts1 = rv["time_stair1_s"]["mean"]
        tsdp = rv["time_sdp_tri_s"]["mean"]
        return (
            f"{label} & ${r_str}$ & {oh} & {s0} & {s1} & {sdp} & {st} & {cb} & "
            f"${ts1:.3f}/{tsdp:.2f}$ & {p_str} \\\\"
        )

    p_potts_m0 = recomp["K8_potts_mixed_m0:SDP_TRI_minus_Stair1_gap_pct"]
    p_potts_m5 = recomp["K8_potts_mixed_m5:SDP_TRI_minus_Stair1_gap_pct"]
    p_thr_m0 = raw_wh["K8_threshold_mixed_m0:SDP_TRI_minus_Stair1_gap"]
    p_thr_m5 = recomp["K8_threshold_mixed_m5:SDP_TRI_minus_Stair1_gap_pct"]

    b3a_rows = "\n".join([
        panel_a_row("K8_potts_mixed_m0", "Potts ($0$)", "7", f"{fmt_p_tex(p_potts_m0['p_holm'], tight=True)} (S1)", True),
        panel_a_row("K8_potts_mixed_m5", "Potts ($5$)", "7", f"{fmt_p_tex(p_potts_m5['p_holm'], tight=True)} (S1)", True),
        panel_a_row("K8_threshold_mixed_m0", "Thresh.\\ ($0$)", "2", f"{fmt_p_tex(p_thr_m0['p_raw'], tight=True)} (n.s.)", True),
        panel_a_row("K8_threshold_mixed_m5", "Thresh.\\ ($5$)", "2", f"{fmt_p_tex(p_thr_m5['p_holm'], tight=True)} (SDP)", True),
        panel_a_row("K8_NC_bilinear_cannib_m0", "Bilin.\\ ($0$)", "1", "Exact", False),
    ])

    m0_ranks = {int(r["rank_cent"]): r for r in c17["summary_by_m"]["m0"]["by_rank"]}
    m5_ranks = {int(r["rank_cent"]): r for r in c17["summary_by_m"]["m5"]["by_rank"]}
    w17 = c17["wilcoxon_holm"]
    r_star_m0 = float(c17["summary_by_m"]["m0"]["r_star_continuous"])
    r_star_m5 = float(c17["summary_by_m"]["m5"]["r_star_continuous"])
    max_viol_sdp = float(c17["max_bound_viol_abs"]["sdp_tri"])
    max_viol_s1 = float(c17["max_bound_viol_abs"]["stair1"])

    b3b_rows = "\n".join(
        f"$r={rk}$ & ${float(c17['rho_osc_by_rank'][str(rk)]):.3f}$ & "
        f"{fmt_pm_tex(m0_ranks[rk]['gap_stair1_mean'], m0_ranks[rk]['gap_stair1_std'], dec=2, tight=True)} & "
        f"{fmt_pm_tex(m0_ranks[rk]['gap_sdp_tri_mean'], m0_ranks[rk]['gap_sdp_tri_std'], dec=2, tight=True)} & "
        f"${m0_ranks[rk]['diff_sdp_minus_s1_mean_pp']:+.2f}$ & "
        f"{fmt_pm_tex(m5_ranks[rk]['gap_stair1_mean'], m5_ranks[rk]['gap_stair1_std'], dec=2, tight=True)} & "
        f"{fmt_pm_tex(m5_ranks[rk]['gap_sdp_tri_mean'], m5_ranks[rk]['gap_sdp_tri_std'], dec=2, tight=True)} & "
        f"${m5_ranks[rk]['diff_sdp_minus_s1_mean_pp']:+.2f}$ & "
        f"${m0_ranks[rk]['time_stair1_mean_s']:.3f}/{m0_ranks[rk]['time_sdp_tri_mean_s']:.2f}$ \\\\"
        for rk in range(1, 8)
    )

    return rf"""\begin{{table}}[tbp]
\centering
\caption{{Polyhedral relaxation hierarchy at $K=8$ (Panel~A, $n=30$ seeds/regime, $0/150$ valid-bound violations) and controlled fixed-$\Frob{{\Pker}}$ centered-rank crossover sweep (Panel~B, $210$ instances, $0/210$ violations within solver tolerances). All gap columns report $\text{{mean}}\pm\text{{SD}}$ in percent (\%); extended best-seed, W/T/L, and dual-valid QCR statistics appear in Online Supplement Tables~S2--S3.}}
\label{{tab:b3}}
\scriptsize
\setlength{{\tabcolsep}}{{1.8pt}}
\renewcommand{{\arraystretch}}{{1.08}}

\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c c c c l @{{}}}}
\toprule
\multicolumn{{10}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{\textbf{{Panel A: $K=8$ Relaxation Hierarchy ($M=5, N_{{\mathrm{{DW}}}}=35, d=0.65, n=30$/regime, $0/150$ bound violations)}}}} \\
\midrule
\textbf{{Regime ($m$)}} & $r$ & \textbf{{OH-McC}} & \textbf{{Stair-0}} & \textbf{{Stair-1}} & \textbf{{SDP}} & \textbf{{SDP+TRI}} & \shortstack{{\textbf{{CB}}\\[-1pt]Regret}} & \shortstack{{$t_{{\mathrm{{S1}}}}/t_{{\mathrm{{SDP}}}}$\\[-1pt](s)}} & $\pHolm$ \\
\midrule
{b3a_rows}
\bottomrule
\end{{tabular*}}

\vspace{{4pt}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l c c c c c c c c @{{}}}}
\toprule
\multicolumn{{9}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{\textbf{{Panel B: Controlled Fixed-$\Frob{{\Pker}}$ Centered-Rank Crossover ($M=8, K=8, N_{{\mathrm{{DW}}}}=56, n=15$/rank, $0/210$ violations\textsuperscript{{$\ddagger$}})}}}} \\
\midrule
\textbf{{Rank}} & $\rhoosc(r)$ & \textbf{{$m=0$ Stair-1}} & \textbf{{$m=0$ SDP+TRI}} & $\Delta_{{m=0}}$ (pp) & \textbf{{$m=5$ Stair-1}} & \textbf{{$m=5$ SDP+TRI}} & $\Delta_{{m=5}}$ (pp) & $t_{{\mathrm{{S1}}}}/t_{{\mathrm{{SDP}}}}$ (s) \\
\midrule
{b3b_rows}
\midrule
\multicolumn{{9}}{{@{{}}>{{\raggedright\arraybackslash}}p{{\textwidth}}@{{}}}}{{Crossover: $r^*={r_star_m0:.2f}$ ($m=0$, $r\in\{{1,2\}}$ SDP+TRI $\pHolm={fmt_p_math(w17['m0_low_r12_SDPTRI_vs_S1']['p_holm'])}$, $r\in\{{5..7\}}$ Stair-1 $\pHolm={fmt_p_math(w17['m0_high_r567_S1_vs_SDPTRI']['p_holm'])}$); $r^*={r_star_m5:.2f}$ ($m=5$, $r\in\{{5..7\}}$ Stair-1 $\pHolm={fmt_p_math(w17['m5_high_r567_S1_vs_SDPTRI']['p_holm'])}$).\textsuperscript{{$\ddagger$}}}} \\
\bottomrule
\end{{tabular*}}

\par\vspace{{2pt}}
\raggedright\scriptsize
\textsuperscript{{$\dagger$}}Compact Bilinear (\texttt{{CB}}) yields invalid LP upper bounds on non-additive kernels ($30/30$ invalid on Potts $m\in\{{0,5\}}$; $12/30$ on threshold $m=0$); values report decoded profit regret (\%).
\textsuperscript{{$\ddagger$}}In Panel~B, $0/210$ dual-bound violations hold within solver tolerances ($\max\abs{{\Delta}}={fmt_p_math(max_viol_s1)}$ for \texttt{{Stair-1}}; Clarabel conic tolerance $\max\abs{{\Delta}}={max_viol_sdp:.5f}$ for \texttt{{SDP}}/\texttt{{SDP+TRI}}). At $m=5, r=1$, \texttt{{Stair-1}} adds $160$ RLT-1 cuts vs.\ $100$ in \texttt{{SDP+TRI}}, giving a cut-budget edge at $r=1$ before \texttt{{SDP+TRI}} leads at $r=2$ and \texttt{{Stair-1}} dominates for $r \ge 3$.
\end{{table}}"""


def main() -> None:
    args = parse_table_args("Table 3: Polyhedral relaxation hierarchy and centered-rank crossover (Sec. 4).")
    k8_sum = load_suite_json("polyhedral_crossover", "k8_and_qcr_summary.json")
    rc = load_suite_json("polyhedral_crossover", "rank_crossover_and_rlt1.json")
    ts = load_suite_json("summary", "track_summary.json")

    k8_regimes = k8_sum["k8_crossover"]["by_regime"]
    raw_wh = k8_sum["k8_crossover"]["wilcoxon_holm"]
    recomp = ts["recomputed_wilcoxon_holm"]["k8_ma500_qcr"]
    c17 = rc["exp_17c_polyhedral_rank_crossover"]

    assert int(c17["n_total_instances"]) == 210
    assert int(c17["total_bound_violations"]) == 0
    assert round(float(c17["max_bound_viol_abs"]["sdp_tri"]), 5) == 0.01586
    assert round(float(k8_regimes["K8_potts_mixed_m0"]["gap_stair1_pct"]["mean"]), 4) == 7.0357
    assert round(float(k8_regimes["K8_potts_mixed_m0"]["gap_sdp_tri_pct"]["mean"]), 4) == 17.1714
    assert round(float(k8_regimes["K8_potts_mixed_m5"]["gap_stair1_pct"]["mean"]), 4) == 1.0940
    assert round(float(k8_regimes["K8_potts_mixed_m5"]["gap_sdp_tri_pct"]["mean"]), 4) == 6.4710
    assert round(float(k8_regimes["K8_threshold_mixed_m5"]["gap_stair1_pct"]["mean"]), 4) == 13.5332
    assert round(float(k8_regimes["K8_threshold_mixed_m5"]["gap_sdp_tri_pct"]["mean"]), 4) == 4.7051
    r_star_m0 = float(c17["summary_by_m"]["m0"]["r_star_continuous"])
    r_star_m5 = float(c17["summary_by_m"]["m5"]["r_star_continuous"])
    assert round(r_star_m0, 2) == 2.84 and round(r_star_m5, 2) == 2.36

    if args.latex:
        print(render_latex(k8_regimes, recomp, raw_wh, c17))
        return

    print("[Panel A: K=8 Relaxation Hierarchy (M=5, N_DW=35, d=0.65, n=30/regime, 0/150 violations)]")
    hdr_a = (
        f"{'Regime (m)':<14}  {'r':>1}  {'OH-McC':>13}  {'Stair-0':>11}  {'Stair-1':>11}  "
        f"{'SDP':>11}  {'SDP+TRI':>11}  {'CB Regret':>12}  {'t_S1/t_SDP':>10}  {'p_Holm'}"
    )
    print(hdr_a)
    print("-" * (len(hdr_a) + 10))
    panel_a_spec = [
        ("K8_potts_mixed_m0", "Potts (0)", "7", f"{fmt_p_plain(recomp['K8_potts_mixed_m0:SDP_TRI_minus_Stair1_gap_pct']['p_holm'])} (S1)", True),
        ("K8_potts_mixed_m5", "Potts (5)", "7", f"{fmt_p_plain(recomp['K8_potts_mixed_m5:SDP_TRI_minus_Stair1_gap_pct']['p_holm'])} (S1)", True),
        ("K8_threshold_mixed_m0", "Thresh. (0)", "2", f"{fmt_p_plain(raw_wh['K8_threshold_mixed_m0:SDP_TRI_minus_Stair1_gap']['p_raw'])} (n.s.)", True),
        ("K8_threshold_mixed_m5", "Thresh. (5)", "2", f"{fmt_p_plain(recomp['K8_threshold_mixed_m5:SDP_TRI_minus_Stair1_gap_pct']['p_holm'])} (SDP)", True),
        ("K8_NC_bilinear_cannib_m0", "Bilin. (0)", "1", "Exact", False),
    ]
    for key, label, r_str, p_str, inv_cb in panel_a_spec:
        rv = k8_regimes[key]
        cb_s = fmt_pm_plain(rv["cb_decoded_regret_pct"]["mean"], rv["cb_decoded_regret_pct"]["std"]) + ("*" if inv_cb else "")
        t_s = f"{rv['time_stair1_s']['mean']:.3f}/{rv['time_sdp_tri_s']['mean']:.2f}"
        print(
            f"{label:<14}  {r_str:>1}  "
            f"{fmt_pm_plain(rv['gap_oh_mccormick_pct']['mean'], rv['gap_oh_mccormick_pct']['std']):>13}  "
            f"{fmt_pm_plain(rv['gap_stair0_pct']['mean'], rv['gap_stair0_pct']['std']):>11}  "
            f"{fmt_pm_plain(rv['gap_stair1_pct']['mean'], rv['gap_stair1_pct']['std']):>11}  "
            f"{fmt_pm_plain(rv['gap_sdp_pct']['mean'], rv['gap_sdp_pct']['std']):>11}  "
            f"{fmt_pm_plain(rv['gap_sdp_tri_pct']['mean'], rv['gap_sdp_tri_pct']['std']):>11}  "
            f"{cb_s:>12}  {t_s:>10}  {p_str}"
        )

    print("\n[Panel B: Controlled Fixed-||P_tilde||_F Centered-Rank Crossover (M=8, K=8, n=15/rank, 0/210 violations)]")
    hdr_b = (
        f"{'Rank':<5}  {'rho_osc':>7}  {'m=0 Stair-1':>11}  {'m=0 SDP+TRI':>11}  {'d_m0(pp)':>8}  "
        f"{'m=5 Stair-1':>11}  {'m=5 SDP+TRI':>11}  {'d_m5(pp)':>8}  {'t_S1/t_SDP':>10}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))
    m0_ranks = {int(r["rank_cent"]): r for r in c17["summary_by_m"]["m0"]["by_rank"]}
    m5_ranks = {int(r["rank_cent"]): r for r in c17["summary_by_m"]["m5"]["by_rank"]}
    for rk in range(1, 8):
        r0, r5 = m0_ranks[rk], m5_ranks[rk]
        rho = float(c17["rho_osc_by_rank"][str(rk)])
        print(
            f"r={rk:<3}  {rho:7.3f}  "
            f"{fmt_pm_plain(r0['gap_stair1_mean'], r0['gap_stair1_std']):>11}  "
            f"{fmt_pm_plain(r0['gap_sdp_tri_mean'], r0['gap_sdp_tri_std']):>11}  "
            f"{r0['diff_sdp_minus_s1_mean_pp']:+8.2f}  "
            f"{fmt_pm_plain(r5['gap_stair1_mean'], r5['gap_stair1_std']):>11}  "
            f"{fmt_pm_plain(r5['gap_sdp_tri_mean'], r5['gap_sdp_tri_std']):>11}  "
            f"{r5['diff_sdp_minus_s1_mean_pp']:+8.2f}  "
            f"{r0['time_stair1_mean_s']:.3f}/{r0['time_sdp_tri_mean_s']:.2f}"
        )
    w17 = c17["wilcoxon_holm"]
    print(
        f"\nCrossover: r*={r_star_m0:.2f} (m=0; low r in {{1,2}} p_Holm={fmt_p_plain(w17['m0_low_r12_SDPTRI_vs_S1']['p_holm'])}, "
        f"high r in {{5..7}} p_Holm={fmt_p_plain(w17['m0_high_r567_S1_vs_SDPTRI']['p_holm'])}); "
        f"r*={r_star_m5:.2f} (m=5; high r in {{5..7}} p_Holm={fmt_p_plain(w17['m5_high_r567_S1_vs_SDPTRI']['p_holm'])})."
    )


if __name__ == "__main__":
    main()
