"""Table 2: Zero-error persistence summary (p_err = 0) for guarded Lagrangian QPBO-P
(Theorem 1, Remark 2; Sec. 3.4) across four benchmark domains, contrasted against
unguarded naive Lagrangian probing (Online Supplement Table S1 for 10-suite breakdown).

Usage:
    python -I experiments/tables/table02_persistence.py
    python -I experiments/tables/table02_persistence.py --latex
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fmt_int, load_suite_metrics, parse_table_args


def render_latex(
    naive: dict,
    block_bits: dict[str, int],
    total_bits: int,
) -> str:
    naive_pct = 100.0 * float(naive["errors"]) / float(naive["certified_bits"])
    return rf"""\begin{{table}}[tbp]
\centering
\caption{{Zero-error persistence summary ($\perr \equiv 0$) for guarded Lagrangian \texttt{{QPBO-P}} (Theorem~\ref{{thm:guarded-qpbo}}) across four benchmark domains, contrasted against unguarded naive Lagrangian probing. The full 10-suite granular breakdown and check counts appear in Online Supplement Table~S1.}}
\label{{tab:b2}}
\scriptsize
\setlength{{\tabcolsep}}{{4.0pt}}
\renewcommand{{\arraystretch}}{{1.10}}
\begin{{tabularx}}{{\textwidth}}{{@{{}} >{{\raggedright\arraybackslash}}p{{3.9cm}} >{{\raggedright\arraybackslash}}X r >{{\raggedright\arraybackslash}}p{{2.6cm}} r @{{}}}}
\toprule
\textbf{{Domain / Baseline}} & \textbf{{Problem Scope}} & \textbf{{Certified Bits}} & \textbf{{Guard / Tolerance}} & \textbf{{Errors ($\perr$)}} \\
\midrule
Naive Lagrangian $\mathrm{{QPBO}}(\lambda^*)$ & Binary BQP ($30$ inst.; ${naive['failed_instances']}/30$ failed; unguarded) & ${fmt_int(naive['certified_bits'])}$ & None (unguarded) & ${naive['errors']}$ (${naive_pct:.2f}\%$) \\
\midrule
Single-period binary, DW+$m$, \& multi-encoding & Binary BQP, DW+$m$, \& $2$-spin sweeps ($+30$ exact MILP pairs) & ${fmt_int(block_bits['single_period_binary_dw_multienc'])}$ & Floor cap., strict $>$ & $0$ ($0.00\%$) \\
Empirical Dominick's POS panels & Beer, Soup, OJ, Tuna (OLS \& OMP; card., $m=5$) & ${fmt_int(block_bits['empirical_dominicks_pos'])}$ & Floor cap., strict $>$ & $0$ ($0.00\%$) \\
Multi-period NBB-DW \& Temporal RLT-1 & $T \in \{{4,8,12\}}$, irregular POS ladders, stockpiling, $2$D phase & ${fmt_int(block_bits['multiperiod_nbb_dw_temporal_rlt1'])}$ & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
Pre-window Stage-1 reduction & Single-period $M \in \{{7..150\}}$ before windowed matheuristic & ${fmt_int(block_bits['prewindow_stage1'])}$ & $\le 10^{{-6}}(1+\abs{{F^*}})$ & $0$ ($0.00\%$) \\
\midrule
\textbf{{Total Guarded Verified}} & \textbf{{Exact column sum (Theorem~\ref{{thm:guarded-qpbo}})}} & \textbf{{${fmt_int(total_bits)}$}} & \textbf{{$\le 10^{{-6}}(1+\abs{{F^*}})$}} & \textbf{{$0$ ($\perr \equiv 0$)}} \\
\bottomrule
\end{{tabularx}}
\end{{table}}"""


def main() -> None:
    args = parse_table_args("Table 2: Zero-error persistence summary (Sec. 3.4).")
    metrics = load_suite_metrics("persistence_audit")
    naive = metrics["naive_baseline"]
    blocks = metrics["domain_blocks"]
    suites = metrics["suites"]

    block_bits = {blk["id"]: 0 for blk in blocks}
    block_errors = {blk["id"]: 0 for blk in blocks}
    total_checks = 0
    for suite in suites:
        dom = suite["domain"]
        block_bits[dom] += int(suite["certified_bits"])
        block_errors[dom] += int(suite["errors"])
        total_checks += int(suite["checks"])

    total_bits = sum(block_bits.values())
    total_errors = sum(block_errors.values())

    assert int(naive["certified_bits"]) == 352 and int(naive["errors"]) == 31
    assert int(naive["failed_instances"]) == 19 and int(naive["n_instances"]) == 30
    assert block_bits["single_period_binary_dw_multienc"] == 106869
    assert block_bits["empirical_dominicks_pos"] == 453
    assert block_bits["multiperiod_nbb_dw_temporal_rlt1"] == 136416
    assert block_bits["prewindow_stage1"] == 3235
    assert total_bits == 246973, f"Expected 246,973 certified bits, got {total_bits}"
    assert total_checks == 5840, f"Expected 5,840 checks, got {total_checks}"
    assert total_errors == 0, f"Expected 0 guarded persistence errors, got {total_errors}"

    if args.latex:
        print(render_latex(naive, block_bits, total_bits))
        return

    header = (
        f"{'Domain / Baseline':<45}  {'Certified Bits':>14}  "
        f"{'Guard / Tolerance':<21}  {'Errors (p_err)':>16}"
    )
    print(header)
    print("-" * len(header))

    naive_pct = 100.0 * float(naive["errors"]) / float(naive["certified_bits"])
    print(
        f"{naive['label']:<45}  {naive['certified_bits']:>14,}  "
        f"{naive['guard']:<21}  {naive['errors']:>4} ({naive_pct:5.2f}%)"
    )
    print("-" * len(header))

    for blk in blocks:
        bid = blk["id"]
        bits = block_bits[bid]
        errs = block_errors[bid]
        pct = 100.0 * errs / bits if bits > 0 else 0.0
        print(
            f"{blk['label']:<45}  {bits:>14,}  "
            f"{blk['guard']:<21}  {errs:>4} ({pct:5.2f}%)"
        )

    print("-" * len(header))
    print(
        f"{'Total Guarded Verified':<45}  {total_bits:>14,}  "
        f"{'<= 1e-6(1+|F*|)':<21}  {total_errors:>4} ( 0.00%)"
    )
    print(
        f"\nAudited across {len(suites)} guarded suites ({total_checks:,} checks); "
        f"naive baseline failed on {naive['failed_instances']}/{naive['n_instances']} instances."
    )


if __name__ == "__main__":
    main()
