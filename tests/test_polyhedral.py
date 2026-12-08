"""Unit tests for centered-rank spectral diagnostics, multi-level polyhedral relaxations
(OH-McCormick, Stair-0, Stair-1, Compact Bilinear, DW SDP+TRI), and dual-valid
QCR / Eigen-OA (Sec. 4.1-4.3, Online Supplement S2.5 Proposition S1, S3).
"""
from __future__ import annotations

import math

import numpy as np

from retail_pricing_or import (
    centered_orthonormal_basis,
    centered_rank,
    dw_oscillation_index,
    exact_bruteforce_bqp,
    generate_binary_pricing_bqp,
    generate_fixed_frob_rank_sweep,
    generate_multitier_instance,
    project_to_compact_bilinear,
    qcr_diagonal_shift_sdp,
    rank_r_centered_kernel,
    rho_osc_endpoints,
    solve_compact_bilinear,
    solve_dw_sdp_tri,
    solve_oh_mccormick,
    solve_qcr_eigen_oa,
    solve_stair0,
    solve_stair1,
)


def test_centered_rank_and_rho_osc_k8_endpoints() -> None:
    """Sec. 4.2 & Supp. Proposition S1 [Eqs. (S14)-(S15)]: exact K=8 endpoints and monotonicity."""
    K = 8
    ep = rho_osc_endpoints(K)
    assert abs(ep["rho_osc_1"] - 1.0 / 6.0) < 1e-12
    assert abs(ep["rho_osc_full"] - math.sqrt(40.0 / 7.0)) < 1e-12
    assert abs(ep["amplification_ratio"] - 6.0 * math.sqrt(40.0 / 7.0)) < 1e-12

    d8 = np.linspace(0.0, 0.35, K)
    U = centered_orthonormal_basis(d8)
    rhos = []
    for r in range(1, K):
        P_r = rank_r_centered_kernel(U, r)
        assert centered_rank(P_r) == r
        assert abs(float(np.linalg.norm(P_r, "fro")) - 1.0) < 1e-12
        rhos.append(dw_oscillation_index(P_r))
    assert abs(rhos[0] - ep["rho_osc_1"]) < 1e-12
    assert abs(rhos[-1] - ep["rho_osc_full"]) < 1e-12
    assert all(b > a for a, b in zip(rhos[:-1], rhos[1:]))


def test_fixed_frob_rank_sweep_preserves_norm_and_rank() -> None:
    """Sec. 4.2: fixed-Frobenius rank sweep builds exact centered rank r in 1..K-1."""
    sweep = generate_fixed_frob_rank_sweep(M=4, K=4, density=0.6, m_constraints=0, seed=7)
    assert set(sweep.keys()) == {1, 2, 3}
    ref_norms = {e: float(np.linalg.norm(P, "fro")) for e, P in sweep[1].pair_kernels.items()}
    for r, inst in sweep.items():
        for e, P in inst.pair_kernels.items():
            assert centered_rank(P) == r
            assert abs(float(np.linalg.norm(P, "fro")) - ref_norms[e]) < 1e-10


def test_polyhedral_relaxation_hierarchy_and_compact_bilinear_breakdown() -> None:
    """Sec. 4.1: valid hierarchy OH-McC >= Stair-0 >= Stair-1 >= exact, SDP+TRI valid,
    Compact Bilinear exact on bilinear vs large centered projection error on Potts.
    """
    inst_bil = generate_multitier_instance(M=4, K=4, density=0.7, kernel="bilinear", m_constraints=3, seed=3)
    res_s0_milp = solve_stair0(inst_bil, solve_milp=True, time_limit=5.0)
    pi_star_bil = float(res_s0_milp["milp_profit"])
    res_oh = solve_oh_mccormick(inst_bil, solve_milp=False, time_limit=5.0)
    res_s1 = solve_stair1(inst_bil, solve_milp=False, time_limit=5.0)
    res_cb = solve_compact_bilinear(inst_bil, solve_lp=True, solve_milp=True, time_limit=5.0)

    assert float(res_oh["lp_ub"]) >= float(res_s0_milp["lp_ub"]) - 1e-5
    assert float(res_s0_milp["lp_ub"]) >= float(res_s1["lp_ub"]) - 1e-5
    assert float(res_s1["lp_ub"]) >= pi_star_bil - 1e-5
    assert abs(float(res_cb["milp_profit"]) - pi_star_bil) < 1e-4

    # On Potts clash, Compact Bilinear incurs strictly positive centered Frobenius projection error,
    # whereas Stair-1 and DW SDP+TRI both remain valid upper bounds.
    inst_potts = generate_multitier_instance(M=4, K=4, density=0.7, kernel="potts_clash", m_constraints=3, seed=5)
    _, proj_info = project_to_compact_bilinear(inst_potts)
    assert float(proj_info["rel_frob_err_centered"]) > 0.1

    potts_s0 = solve_stair0(inst_potts, solve_milp=True, time_limit=5.0)
    pi_star_potts = float(potts_s0["milp_profit"])
    potts_s1 = solve_stair1(inst_potts, solve_milp=False, time_limit=5.0)
    potts_sdp = solve_dw_sdp_tri(inst_potts, max_rounds=1, tri_cuts_per_round=40, rlt_cuts_per_round=30)

    assert float(potts_s1["lp_ub"]) >= pi_star_potts - 1e-4
    assert float(potts_sdp["sdp_tri_ub"]) >= pi_star_potts - 1e-3
    assert float(potts_sdp["sdp_tri_ub"]) <= float(potts_sdp["sdp_ub"]) + 1e-3


def test_dual_valid_qcr_and_eigen_oa() -> None:
    """Sec. 4.3 & Supp. S3: QCR shift guarantees lambda_min(Q_c) >= 1e-7, exact binary energy
    preservation, and valid SDP / Eigen-OA dual bounds against exact brute force.
    """
    bqp = generate_binary_pricing_bqp(n=8, density=0.5, halo_frac=0.45, m_constraints=2, seed=11)
    bf = exact_bruteforce_bqp(bqp)
    A_le, b_le = bqp.standard_le_matrix()

    shift = qcr_diagonal_shift_sdp(
        bqp.c_min, bqp.W_min_upper, sense="min", constraints_A=A_le, constraints_b=b_le
    )
    Q_c = shift["Q_convex_min"]
    c_new = shift["c_shifted_min"]
    assert float(shift["min_eig_Q_convex"]) >= 1e-7 - 1e-12
    assert float(np.min(np.linalg.eigvalsh(Q_c))) >= 1e-7 - 1e-12

    # Exact identity x^T Q_c x + c_new^T x == E_0(x) for every x in {0, 1}^n.
    rng = np.random.default_rng(11)
    for _ in range(20):
        x = rng.integers(0, 2, size=bqp.n).astype(np.float64)
        e_orig = bqp.eval_energy(x)
        e_qcr = float(x @ Q_c @ x + c_new @ x)
        assert abs(e_orig - e_qcr) < 1e-9

    oa = solve_qcr_eigen_oa(
        bqp.c_min, bqp.W_min_upper, const=0.0, sense="min", A_ub=A_le, b_ub=b_le,
        time_limit=3.0, n_rr_draws=15, run_eigen_oa=True, max_oa_iter=6, seed=0,
    )
    assert oa["sdp_bound_violated"] is False
    assert oa["sdp_bound_profit"] >= bf["F_star"] - 1e-4
    assert oa["dual_bound_profit"] >= bf["F_star"] - 1e-4
    assert oa["best_profit"] <= bf["F_star"] + 1e-6
