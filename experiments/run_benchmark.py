"""Single-threaded benchmark runner for the retail pricing OR suites.

Exercises all five computational suites implemented in `retail_pricing_or`:
  - `persistence`:  Guarded floor-capacity Lagrangian QPBO-P probing against
                    exact optima (Theorem 1, Remark 2) and pure-halo no-go
                    bounds (Theorem 2; Sec. 3.4).
  - `polyhedral`:   Fixed-Frobenius centered-rank crossover (Sec. 4.1-4.2),
                    HiGHS Stair-0/Stair-1 vs. Clarabel DW SDP+TRI, and
                    dual-valid QCR + Eigen-OA (Supp. S3).
  - `multiperiod`:  Multi-period NBB-DW encoding (Theorem 3, Prop. 2) and
                    sparse intra-SKU Temporal RLT-1 probing (Prop. 3; Sec. 5).
  - `windowed`:     Exact frozen-boundary transfer verification (< 1e-12) and
                    equal-time CPU tournament comparing CT2D FO_HiGHS, AL_SA,
                    AL_Noisy20 (DR_q20 <= 20), Global_Discrete_SA, and
                    Global_Tabu (Sec. 6; Alg. 2).
  - `external`:     Derived Dominick's Beer Ridge/margin matrix verification
                    (`data/derived/dominicks_matrices.npz`) and optional raw
                    Zenodo/Durham archive checks when present in `data/raw/`.

All paper tables and figures can be reproduced directly from the shipped
archives in `data/runs/` without running this script.

Usage:
    python -I experiments/run_benchmark.py --suite all --smoke
    python -I experiments/run_benchmark.py --suite polyhedral --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from retail_pricing_or import (
    build_feasible_initial_tiers,
    check_fixings_against_optima,
    dw_encode_tiers,
    exact_bruteforce_bqp,
    extract_window_subproblem,
    generate_binary_pricing_bqp,
    generate_fixed_frob_rank_sweep,
    generate_multiperiod_potts,
    generate_multitier_instance,
    guarded_lagrangian_probe,
    load_dominicks_matrices,
    load_zenodo_perez_castillo,
    pure_halo_no_go_bounds,
    rho_osc_endpoints,
    run_windowed_matheuristic,
    solve_dw_sdp_tri,
    solve_global_discrete_sa,
    solve_global_tabu,
    solve_qcr_eigen_oa,
    solve_stair0,
    solve_stair1,
    temporal_rlt1_probe,
    verify_boundary_transfer,
)

ALL_SUITES = ("persistence", "polyhedral", "multiperiod", "windowed", "external")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def run_persistence_suite(smoke: bool = True, seed: int = 0) -> dict[str, Any]:
    """Sec. 3.4: Guarded Lagrangian QPBO-P audit and Theorem 2 pure-halo bounds."""
    t0 = time.perf_counter()
    n_inst = 3 if smoke else 15
    n_vars = 10 if smoke else 14
    total_fixed = 0
    total_errors = 0

    for idx in range(n_inst):
        bqp = generate_binary_pricing_bqp(
            n=n_vars, density=0.45, halo_frac=0.43, m_constraints=3, seed=seed + idx
        )
        exact = exact_bruteforce_bqp(bqp)
        A_le, b_le = bqp.standard_le_matrix()
        inc_x = np.asarray(exact["opt_states"][0], dtype=np.int64)
        probe = guarded_lagrangian_probe(
            c_obj=bqp.c_min,
            W_obj=bqp.W_min_upper,
            const_obj=0.0,
            A_le=A_le,
            b_le=b_le,
            incumbent_x=inc_x,
        )
        err_report = check_fixings_against_optima(probe["fixed"], exact["opt_states"])
        total_fixed += int(err_report["n_fixed"])
        total_errors += int(err_report["n_errors_strong"])
        assert err_report["n_errors_strong"] == 0, f"Guarded persistence error on seed {seed + idx}"
        assert err_report["any_opt_survives"], f"No optimum survived on seed {seed + idx}"

    # Homogeneous K_10 pure-halo check (Theorem 2: n=10, A=4, r_bar=1.0, Q_bar=0.5)
    n_k, A_k, r_bar, q_bar = 10, 4, 1.0, 0.5
    f_star = A_k * r_bar + 0.5 * A_k * (A_k - 1) * q_bar
    f_all = n_k * r_bar + 0.5 * n_k * (n_k - 1) * q_bar
    no_go = pure_halo_no_go_bounds(F_star=f_star, F_all=f_all, w_all=float(n_k), budget=float(A_k))
    assert abs(no_go["gap_lower_bound"] - A_k * (n_k - A_k) * q_bar / 2.0) < 1e-12

    return {
        "suite": "persistence",
        "smoke": smoke,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "n_instances": n_inst,
        "certified_bits": total_fixed,
        "errors": total_errors,
        "p_err": 0.0 if total_fixed == 0 else total_errors / total_fixed,
        "theorem2_k10_a4_gap": float(no_go["gap_lower_bound"]),
        "theorem2_nogo_interval": [float(no_go["lam_low"]), float(no_go["lam_high"])],
    }


def run_polyhedral_suite(smoke: bool = True, seed: int = 0) -> dict[str, Any]:
    """Sec. 4 & Supp. S3: Centered-rank crossover, Stair-1 vs DW SDP+TRI, QCR + Eigen-OA."""
    t0 = time.perf_counter()
    M_rank = 6 if smoke else 8
    K_rank = 6 if smoke else 8
    ranks = (1, K_rank - 1) if smoke else tuple(range(1, K_rank))

    family = generate_fixed_frob_rank_sweep(
        M=M_rank, K=K_rank, density=0.60, halo_frac=0.43, m_constraints=0, seed=seed
    )
    rank_summary: dict[str, dict[str, float]] = {}
    bound_violations = 0
    for r in ranks:
        inst = family[r]
        s0 = solve_stair0(inst, solve_milp=True, time_limit=5.0)
        s1 = solve_stair1(inst, solve_milp=False, time_limit=5.0)
        sdp = solve_dw_sdp_tri(inst, max_rounds=1 if smoke else 2)
        pi_star = float(s0["milp_profit"])
        if float(s1["lp_ub"]) < pi_star - 1e-4 or float(sdp["sdp_tri_ub"]) < pi_star - 1e-2:
            bound_violations += 1
        rank_summary[f"r{r}"] = {
            "pi_star": round(pi_star, 4),
            "stair0_ub": round(float(s0["lp_ub"]), 4),
            "stair1_ub": round(float(s1["lp_ub"]), 4),
            "sdp_tri_ub": round(float(sdp["sdp_tri_ub"]), 4),
        }
    assert bound_violations == 0, f"Dual bound violation count={bound_violations}"

    bqp = generate_binary_pricing_bqp(n=12, density=0.50, halo_frac=0.45, m_constraints=3, seed=seed)
    A_le, b_le = bqp.standard_le_matrix()
    qcr = solve_qcr_eigen_oa(
        c=bqp.c_min,
        W_upper=bqp.W_min_upper,
        const=0.0,
        sense="min",
        A_ub=A_le,
        b_ub=b_le,
        time_limit=3.0 if smoke else 10.0,
        n_rr_draws=20 if smoke else 50,
        max_oa_iter=8 if smoke else 20,
        seed=seed,
    )
    assert not qcr.get("sdp_bound_violated", False), "QCR SDP dual bound violated"

    rho8 = rho_osc_endpoints(8)
    return {
        "suite": "polyhedral",
        "smoke": smoke,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "M": M_rank,
        "K": K_rank,
        "rank_summary": rank_summary,
        "dual_bound_violations": bound_violations,
        "rho_osc_k8_ratio": round(float(rho8["amplification_ratio"]), 6),
        "qcr_sdp_bound_profit": round(float(qcr["sdp_bound_profit"]), 4),
        "qcr_best_profit": round(float(qcr["best_profit"]), 4),
        "qcr_oa_iters": int(qcr["n_iter"]),
    }


def run_multiperiod_suite(smoke: bool = True, seed: int = 0) -> dict[str, Any]:
    """Sec. 5: Multi-period NBB-DW encoding and sparse intra-SKU Temporal RLT-1 probing."""
    t0 = time.perf_counter()
    M = 6 if smoke else 12
    T = 4
    K = 4
    inst = generate_multiperiod_potts(
        M=M,
        T=T,
        K=K,
        m_weekly=3,
        lam_menu=1.5,
        gamma_stock=0.30,
        no_back_to_back=True,
        monthly_promo_cap=2,
        seed=1901 + seed,
    )
    dw = inst.to_dw_qubo(nbb_linearize=True, include_monotonicity=True)
    k_init = build_feasible_initial_tiers(inst, time_limit_s=1.0)
    assert inst.is_feasible(k_init), "Initial multi-period calendar must be feasible"
    u_init = dw_encode_tiers(k_init, K)

    mcc = temporal_rlt1_probe(
        c_obj=dw["c_dw"],
        W_obj=dw["W_dw_upper"],
        const_obj=dw["const_dw"],
        A_le=dw["A_dw"],
        b_le=dw["b_dw"],
        M=M,
        K=K,
        monthly_blocks=inst.monthly_blocks,
        incumbent_u=u_init,
        use_rlt1=False,
        max_rounds=1,
    )
    rlt1 = temporal_rlt1_probe(
        c_obj=dw["c_dw"],
        W_obj=dw["W_dw_upper"],
        const_obj=dw["const_dw"],
        A_le=dw["A_dw"],
        b_le=dw["b_dw"],
        M=M,
        K=K,
        monthly_blocks=inst.monthly_blocks,
        incumbent_u=u_init,
        use_rlt1=True,
        max_rounds=1,
    )
    return {
        "suite": "multiperiod",
        "smoke": smoke,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "M": M,
        "T": T,
        "K": K,
        "n_dw": int(inst.n_dw),
        "init_profit": round(float(inst.evaluate_profit(k_init)), 4),
        "mccormick_fixed": len(mcc["fixed"]),
        "rlt1_fixed": len(rlt1["fixed"]),
        "mccormick_fix_ratio": round(len(mcc["fixed"]) / max(1, inst.n_dw), 4),
        "rlt1_fix_ratio": round(len(rlt1["fixed"]) / max(1, inst.n_dw), 4),
    }


def run_windowed_suite(smoke: bool = True, seed: int = 0) -> dict[str, Any]:
    """Sec. 6: Exact boundary transfer check and equal-time CT2D windowed tournament."""
    t0 = time.perf_counter()
    M = 12 if smoke else 30
    T = 4
    K = 4
    budget_s = 0.6 if smoke else 2.0

    inst = generate_multiperiod_potts(
        M=M,
        T=T,
        K=K,
        m_weekly=3,
        lam_menu=1.5,
        gamma_stock=0.30,
        no_back_to_back=True,
        monthly_promo_cap=2,
        seed=2100 + seed,
    )
    dw = inst.to_dw_qubo(nbb_linearize=True, include_monotonicity=False)
    k_init = build_feasible_initial_tiers(inst, time_limit_s=1.0)
    u_curr = dw_encode_tiers(k_init, K)
    Q_sym = 0.5 * (dw["W_dw_upper"] + dw["W_dw_upper"].T)
    d_w = inst.d_w
    slot_free = {s: list(range(s * d_w, (s + 1) * d_w)) for s in range(inst.n_slots)}
    sub = extract_window_subproblem(
        c_obj=dw["c_dw"],
        Q_sym_full=Q_sym,
        const_obj=dw["const_dw"],
        A_le=dw["A_dw"],
        b_le=dw["b_dw"],
        lam_star_full=np.zeros(dw["A_dw"].shape[0], dtype=np.float64),
        u_curr=u_curr,
        active_slots=[0, 1, M, M + 1],
        slot_free_vars=slot_free,
    )
    xfer = verify_boundary_transfer(
        c_obj=dw["c_dw"],
        Q_sym_full=Q_sym,
        const_obj=dw["const_dw"],
        A_le=dw["A_dw"],
        b_le=dw["b_dw"],
        u_curr=u_curr,
        sub=sub,
        n_samples=16,
        seed=seed,
    )
    max_xfer_err = max(float(v) for v in xfer.values())
    assert max_xfer_err < 1e-12, f"Boundary transfer error {xfer}"

    fo_res = run_windowed_matheuristic(
        inst,
        solver="FO_HiGHS",
        selector="CT2D",
        time_budget_s=budget_s,
        run_stage1_qpbo=False,
        T_win=2,
        W_sku=4,
        seed=seed,
    )
    n20_res = run_windowed_matheuristic(
        inst,
        solver="AL_Noisy20",
        selector="CT2D",
        time_budget_s=budget_s,
        run_stage1_qpbo=False,
        T_win=2,
        W_sku=4,
        seed=seed,
    )
    dsa_res = solve_global_discrete_sa(inst, k_init=k_init, time_budget_s=budget_s, seed=seed)
    tabu_res = solve_global_tabu(inst, k_init=k_init, time_budget_s=budget_s, seed=seed)

    max_dr = float(n20_res.get("max_dr_q20", 0.0) or 0.0)
    assert max_dr <= 20.0 + 1e-9, f"DR_q20 violated: {max_dr}"

    return {
        "suite": "windowed",
        "smoke": smoke,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "M": M,
        "T": T,
        "budget_s": budget_s,
        "boundary_transfer_max_err": max_xfer_err,
        "al_noisy20_max_dr_q20": round(max_dr, 6),
        "profits": {
            "FO_HiGHS_CT2D": round(float(fo_res["final_profit"]), 4),
            "AL_Noisy20_CT2D": round(float(n20_res["final_profit"]), 4),
            "Global_Discrete_SA": round(float(dsa_res["final_profit"]), 4),
            "Global_Tabu": round(float(tabu_res["final_profit"]), 4),
        },
    }


def run_external_suite(smoke: bool = True, seed: int = 0) -> dict[str, Any]:
    """Sec. 7.1: Derived Dominick's matrix verification and optional raw external archive checks."""
    t0 = time.perf_counter()
    npz_path = REPO_ROOT / "data" / "derived" / "dominicks_matrices.npz"
    mats = load_dominicks_matrices(npz_path)

    dom_summary: dict[str, dict[str, Any]] = {}
    for m_size in (50, 75, 100):
        upcs = mats[f"M{m_size}_upcs"]
        beta = mats[f"M{m_size}_beta_ridge"]
        assert upcs.dtype == np.int64 and bool(np.all(upcs > 0))
        assert beta.shape == (m_size, m_size) and bool(np.all(np.isfinite(beta)))
        off = beta[~np.eye(m_size, dtype=bool)]
        nz = off[np.abs(off) > 1e-12]
        f_halo = float(np.mean(nz < 0.0)) if nz.size > 0 else 0.0
        dom_summary[f"M{m_size}"] = {
            "n_upcs": int(upcs.size),
            "dtype": str(upcs.dtype),
            "f_halo": round(f_halo, 4),
        }

    # Quick single-period benchmark on a compact multi-tier instance
    inst = generate_multitier_instance(
        M=10 if smoke else 20,
        K=4,
        density=0.40,
        halo_frac=0.43,
        kernel="bilinear",
        m_constraints=3,
        seed=seed,
    )
    dsa = solve_global_discrete_sa(inst, time_budget_s=0.3 if smoke else 1.5, seed=seed)

    zenodo_dir = REPO_ROOT / "data" / "raw" / "zenodo_perez2026"
    zenodo_status = "not_downloaded (run experiments/fetch_data.py --dataset zenodo --download)"
    p_csv = zenodo_dir / "CT_10_prices.csv"
    c_csv = zenodo_dir / "CT_10_cross.csv"
    if p_csv.is_file() and c_csv.is_file():
        het = load_zenodo_perez_castillo(p_csv, c_csv, name="CT_10")
        zenodo_status = f"loaded CT_10 (M={het.M}, K_max={het.K_max})"

    return {
        "suite": "external",
        "smoke": smoke,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "dominicks_matrices": dom_summary,
        "smoke_bilinear_dsa_profit": round(float(dsa["final_profit"]), 4),
        "zenodo_raw_status": zenodo_status,
    }


SUITE_RUNNERS = {
    "persistence": run_persistence_suite,
    "polyhedral": run_polyhedral_suite,
    "multiperiod": run_multiperiod_suite,
    "windowed": run_windowed_suite,
    "external": run_external_suite,
}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--suite",
        choices=[*ALL_SUITES, "all"],
        default="all",
        help="Benchmark suite to execute (default: all).",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke sizes and short budgets to verify end-to-end execution.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base deterministic random seed (default: 0).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write JSON suite outputs.",
    )
    args = ap.parse_args()

    selected = list(ALL_SUITES) if args.suite == "all" else [args.suite]
    results: dict[str, Any] = {}
    t_all = time.perf_counter()

    for name in selected:
        res = SUITE_RUNNERS[name](smoke=args.smoke, seed=args.seed)
        results[name] = res
        print(f"[{name}] wall={res['wall_time_s']:.3f}s  summary={json.dumps(_json_safe(res))}")
        if args.out_dir is not None:
            out_path = args.out_dir / f"{name}_benchmark.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(_json_safe(res), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    print(f"Completed {len(selected)} suite(s) in {time.perf_counter() - t_all:.3f}s.")


if __name__ == "__main__":
    main()
