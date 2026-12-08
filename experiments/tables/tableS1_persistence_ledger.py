"""Online Supplement Table S1: Granular 10-suite zero-error persistence verification ledger
(p_err = 0; Main Text Theorem 1, Remark 2; Online Supplement Sec. S4), contrasted against
unguarded naive Lagrangian probing.

Usage:
    python -I experiments/tables/tableS1_persistence_ledger.py
    python -I experiments/tables/tableS1_persistence_ledger.py --latex
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fmt_int, load_suite_jsonl, load_suite_metrics, parse_table_args

CHECK_UNIT = {
    "binary_and_dw_verification": "inst.",
    "multiperiod_menu_cost_sweep": "runs",
    "exact_milp_preprocessor_pairs": "pairs",
    "empirical_dominicks_pos_panels": "configs",
    "temporal_rlt1_closure": "runs",
    "temporal_rlt1_2d_phase_sweep": "runs",
    "spatiotemporal_2d_and_pos_grids": "inst.",
    "multi_encoding_phase_and_pos": "checks",
    "extended_multiperiod_scaleup": "records",
    "prewindow_stage1_reduction": "checks",
}


def render_latex(
    naive: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
    total_bits: int,
    total_checks: int,
    uniform_runs: int,
) -> str:
    naive_pct = 100.0 * float(naive["errors"]) / float(naive["certified_bits"])
    s1 = by_id["binary_and_dw_verification"]
    s2 = by_id["multiperiod_menu_cost_sweep"]
    s3 = by_id["exact_milp_preprocessor_pairs"]
    s4 = by_id["empirical_dominicks_pos_panels"]
    s5 = by_id["temporal_rlt1_closure"]
    s6 = by_id["temporal_rlt1_2d_phase_sweep"]
    s7 = by_id["spatiotemporal_2d_and_pos_grids"]
    s8 = by_id["multi_encoding_phase_and_pos"]
    s9 = by_id["extended_multiperiod_scaleup"]
    s10 = by_id["prewindow_stage1_reduction"]

    s3_mt = int(s3["breakdown"]["multilevel_k8_pairs"])
    s3_bqp = int(s3["breakdown"]["sparse_bqp_pairs"])
    s4_ct10 = int(s4["auxiliary_ct10_bits"])
    s7_dom = int(s7["breakdown"]["dominicks_30x4_bits"])
    s7_pos = int(s7["breakdown"]["nonuniform_pos_grids_bits"])
    s8_heur = int(s8["breakdown"]["dw_twospin_heuristic_bits"])
    s8_orac = int(s8["breakdown"]["dw_twospin_oracle_bits"])
    s8_dw_chk = int(s8["breakdown"]["dw_twospin_checks"])
    s8_bqp_chk = int(s8["breakdown"]["exact_binary_bqp_checks"])
    s8_aux_bqp = int(s8["auxiliary_binary_bqp_bits"])

    return rf"""\begin{{table}}[tbp]
\centering
\caption{{Granular 10-suite zero-error persistence verification ledger ($\perr \equiv 0$) for guarded Lagrangian \texttt{{QPBO-P}} (main text Theorem~1 and its residual-cut probing remark), contrasted against unguarded naive Lagrangian probing. Cumulative certified variable fixings and check counts are reported separately without conflation.}}
\label{{tab:s1}}
\scriptsize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabularx}}{{\textwidth}}{{@{{}} >{{\raggedright\arraybackslash}}p{{3.3cm}} >{{\raggedright\arraybackslash}}X r r >{{\raggedright\arraybackslash}}p{{2.55cm}} r @{{}}}}
\toprule
\textbf{{Benchmark Suite}} & \textbf{{Problem Regime \& Method Scope}} & \textbf{{Certified Bits}} & \textbf{{Checks}} & \textbf{{Guard / Tol.}} & \textbf{{Errors ($\perr$)}} \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\emph{{Unguarded Baseline (Violates Main Text Theorem~1)}}}} \\
Naive Lagrangian $\mathrm{{QPBO}}(\lambda^*)$ & Binary BQP ($30$ inst.; ${naive['failed_instances']}/30$ instances failed) & ${fmt_int(naive['certified_bits'])}$ & $30$ inst. & None (unguarded) & ${naive['errors']}$ (${naive_pct:.2f}\%$) \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\emph{{Guarded Suites (Certified Zero Error)}}}} \\
Binary \& DW+$m$ verification & $30$ binary + $40$ DW+$m$ ($4$ dual schemes; $190$ runs) & ${fmt_int(s1['certified_bits'])}$ & $70$ inst.\textsuperscript{{d}} & Floor cap., strict $>$ & $0$ ($0.00\%$) \\
Multi-period menu-cost sweep & $T \in \{{4,8\}}$, Dominick's + synth.\ (Naive, NBB-DW) & ${fmt_int(s2['certified_bits'])}$ & ${fmt_int(s2['checks'])}$ runs & Floor cap., strict $>$ & $0$ ($0.00\%$) \\
Exact MILP preprocessor pairs & Multi-level $K=8$ (${s3_mt}$) + sparse BQP (${s3_bqp}$) & ---\textsuperscript{{a}} & ${s3_mt + s3_bqp}$ pairs & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
Four Dominick's POS panels & Beer, Soup, OJ, Tuna (OLS \& OMP; card., $m=5$) & ${fmt_int(s4['certified_bits'])}$\textsuperscript{{b}} & ${s4['checks']}$ configs & Floor cap., strict $>$ & $0$ ($0.00\%$) \\
Temporal RLT-1 closure & $72$ calendars $\times$ $3$ probings (monthly cap only) & ${fmt_int(s5['certified_bits'])}$ & ${fmt_int(s5['checks'])}$ runs & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
Temporal RLT-1 2D phase sweep & $\eta_{{\mathrm{{potts}}}} \times \lammenu$ grid ($200$ inst.\ $\times$ $3$ probings) & ${fmt_int(s6['certified_bits'])}$ & ${fmt_int(s6['checks'])}$ runs & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
2D spatiotemporal \& POS grids & Dominick's $30\times 4$ ($6/8$ proven, ${fmt_int(s7_dom)}$) + $5$ POS grids (${fmt_int(s7_pos)}$) & ${fmt_int(s7['certified_bits'])}$ & ${s7['checks']}$ inst. & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
Multi-encoding phase \& POS & DW/2-spin ($m \in \{{1..5\}}$; ${fmt_int(s8_dw_chk)}$) + exact BQP (${s8_bqp_chk}$) & ${fmt_int(s8['certified_bits'])}$\textsuperscript{{c}} & ${fmt_int(s8['checks'])}$ checks & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
Extended multi-period scale-up & $T \in \{{4,8,12\}}$, $4$ POS cats., NBB-DW \& Temp.\ RLT-1 & ${fmt_int(s9['certified_bits'])}$ & ${fmt_int(s9['checks'])}$ records & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
Pre-window Stage-1 reduction & Single-period $M \in \{{7..150\}}$ before windowed solver & ${fmt_int(s10['certified_bits'])}$ & ${s10['checks']}$ checks & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
\midrule
\textbf{{Total Guarded Verified}} & \textbf{{Exact column sums (Main Text Theorem~1)}} & \textbf{{${fmt_int(total_bits)}$}} & \textbf{{${fmt_int(total_checks)}$}} & \textbf{{$\le 10^{{-6}}(1+\abs{{F^*}})$}} & \textbf{{$0$ ($\perr \equiv 0$)}} \\
\bottomrule
\end{{tabularx}}
\par\vspace{{2pt}}
\raggedright\scriptsize
\textsuperscript{{a}}Exact full-vs-reduced MILP objective parity verified on ${s3_mt + s3_bqp}$ proven optimal pairs ($\max\abs{{\Delta F^*}} \le 2.84\times 10^{{-14}}$); excluded from the bit sum to avoid double counting.
\textsuperscript{{b}}Additionally fixes ${s4_ct10}/{s4_ct10}$ bits to proven optimality on \texttt{{CT\_10}} ($0$ errors).
\textsuperscript{{c}}Exact bit sum across ${fmt_int(s8_dw_chk)}$ DW/2-spin checks (${fmt_int(s8_heur)}$ heuristic + ${fmt_int(s8_orac)}$ oracle); the ${s8_bqp_chk}$ exact binary BQP checks verify an additional ${fmt_int(s8_aux_bqp)}$ certified bits ($600$ phase sweep + $274$ constrained BQP; $0$ errors) beyond the exact ${fmt_int(total_bits)}$ tabulated column sum.
\textsuperscript{{d}}Row~1 counts $70$ distinct instances across $190$ dual-scheme runs; summing the tabulated Checks column yields exactly ${fmt_int(total_checks)}$ (summing all $190$ scheme runs in Row~1 yields ${fmt_int(uniform_runs)}$ total runs/checks).
\end{{table}}"""


def main() -> None:
    args = parse_table_args("Online Supplement Table S1: 10-suite persistence ledger (Supp. S4).")
    metrics = load_suite_metrics("persistence_audit")
    naive = metrics["naive_baseline"]
    suites = metrics["suites"]
    by_id = {s["id"]: s for s in suites}

    assert len(suites) == 10, f"Expected 10 guarded suites, got {len(suites)}"
    total_bits = sum(int(s["certified_bits"]) for s in suites)
    total_checks = sum(int(s["checks"]) for s in suites)
    total_errors = sum(int(s["errors"]) for s in suites)
    uniform_runs = total_checks - int(by_id["binary_and_dw_verification"]["checks"]) + int(
        by_id["binary_and_dw_verification"]["runs"]
    )

    assert int(naive["certified_bits"]) == 352 and int(naive["errors"]) == 31
    assert int(naive["failed_instances"]) == 19
    assert total_bits == 246973, f"Expected 246,973 certified bits, got {total_bits}"
    assert total_checks == 5840, f"Expected 5,840 checks, got {total_checks}"
    assert uniform_runs == 5960, f"Expected 5,960 uniform runs, got {uniform_runs}"
    assert total_errors == 0, f"Expected 0 guarded persistence errors, got {total_errors}"
    assert int(by_id["empirical_dominicks_pos_panels"]["auxiliary_ct10_bits"]) == 16
    assert int(by_id["multi_encoding_phase_and_pos"]["auxiliary_binary_bqp_bits"]) == 874

    # Cross-check raw multi-encoding and binary BQP JSONL streams directly
    bridge_heur = bridge_orac = bridge_checks = bridge_errs = 0
    for rec in load_suite_jsonl("persistence_audit", "multi_encoding_bridge.jsonl"):
        kind = rec.get("kind")
        if kind not in ("A1_audit", "A2_phase", "A3_dominicks"):
            continue
        for mv in rec["res"].values():
            if kind == "A1_audit":
                for sub in ("heur", "oracle"):
                    if sub in mv:
                        bridge_checks += 1
                        nf = int(mv[sub]["n_fixed"])
                        if sub == "heur":
                            bridge_heur += nf
                        else:
                            bridge_orac += nf
                        bridge_errs += int(mv[sub]["p_err_count"])
            else:
                bridge_checks += 1
                bridge_heur += int(mv.get("n_fixed", 0))
                bridge_errs += int(mv.get("errors_vs_opt", 0))
    assert bridge_checks == 3940 and bridge_heur == 102069 and bridge_orac == 1194 and bridge_errs == 0

    bqp_phase_bits = bqp_const_bits = bqp_checks = 0
    for rec in load_suite_jsonl("persistence_audit", "binary_bqp_anytime.jsonl"):
        sub = rec.get("sub")
        if sub == "phase04" and rec.get("highs20_proven") == 1.0:
            bqp_checks += 1
            bqp_phase_bits += int(rec.get("n_fixed", 0))
            assert int(rec.get("p_err_disagree_bits", 0)) == 0
        elif sub == "track04":
            hm = rec["res"].get("HiGHS_McCormick", {}).get("last", {})
            q_al = rec["res"].get("QPBO-P+AL_QUBO", {})
            if hm.get("optimal") and "n_fixed" in q_al:
                bqp_checks += 1
                bqp_const_bits += int(q_al["n_fixed"])
    assert bqp_checks == 82 and bqp_phase_bits == 600 and bqp_const_bits == 274

    if args.latex:
        print(render_latex(naive, by_id, total_bits, total_checks, uniform_runs))
        return

    header = (
        f"{'Benchmark Suite':<34}  {'Certified Bits':>14}  {'Checks':>14}  "
        f"{'Guard / Tol.':<20}  {'Errors (p_err)':>14}"
    )
    print(header)
    print("-" * len(header))
    naive_pct = 100.0 * float(naive["errors"]) / float(naive["certified_bits"])
    naive_chk = f"{naive['n_instances']} inst."
    print(
        f"{naive['label']:<34}  {naive['certified_bits']:>14,}  "
        f"{naive_chk:>14}  {naive['guard']:<20}  "
        f"{naive['errors']:>3} ({naive_pct:5.2f}%)"
    )
    print("-" * len(header))
    for s in suites:
        bits_s = "---" if s.get("excluded_from_bit_sum") else f"{int(s['certified_bits']):,}"
        chk_s = f"{int(s['checks']):,} {CHECK_UNIT[s['id']]}"
        print(
            f"{s['label']:<34}  {bits_s:>14}  {chk_s:>14}  "
            f"{s['guard']:<20}  {int(s['errors']):>3} ( 0.00%)"
        )
    print("-" * len(header))
    print(
        f"{'Total Guarded Verified':<34}  {total_bits:>14,}  "
        f"{f'{total_checks:,} total':>14}  {'<= 1e-6(1+|F*|)':<20}  "
        f"{total_errors:>3} ( 0.00%)"
    )
    print(
        f"\nUniform dual-scheme run total: {uniform_runs:,}; "
        f"auxiliary certified bits: +{by_id['multi_encoding_phase_and_pos']['auxiliary_binary_bqp_bits']} "
        f"(binary BQP) and +{by_id['empirical_dominicks_pos_panels']['auxiliary_ct10_bits']} (CT_10)."
    )


if __name__ == "__main__":
    main()
