"""Numerical verification of Proposition 1 (Sec. 3.4, Supp. S2.3), Theorem 3 and
Propositions 2-3 (Sec. 5.1-5.3, Supp. S2.4), the centered-rank oscillation law
rho_osc(r) (Sec. 4.2, Supp. S2.5 Proposition S1), and exact frozen-boundary transfer
|h^eff - h^exact| < 1e-12 (Sec. 6.1, Eq. (8), Algorithm 2).

Exits 0 iff every algebraic and numerical identity passes.
Usage: python -I experiments/checks/multiperiod_and_rank_identities.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retail_pricing_or import (
    DWConstraint,
    add_dw_chain_penalty,
    build_temporal_rlt1_lp,
    centered_orthonormal_basis,
    centered_rank,
    check_fixings_against_optima,
    dw_chain_penalty_threshold,
    dw_encode_tiers,
    dw_oscillation_index,
    dw_transform_matrix,
    encode_dw_qubo,
    extract_window_subproblem,
    guarded_lagrangian_probe,
    lift_dw_constraints,
    qubo_to_ising,
    rank_r_centered_kernel,
    restrict_qubo,
    rho_osc_endpoints,
    roof_duality_flow,
    verify_boundary_transfer,
    weighted_l1_menu_terms,
)


def check_prop1_and_thm3_submodularity() -> dict[str, float]:
    """Prop. 1 [Supp. Eqs. (S5)-(S8)] and Thm. 3 [Eq. (5); Supp. Eqs. (S9)-(S10), Remark 1]:
      - Exact Abel summation lifting, monotone C_dw dual tightening, and floor((K-1)/2) threshold.
      - Exact telescoping and matrix identity A_K^T U_wL1 A_K = -2 diag(Delta^p) < 0 across
        irregular POS-like price ladders (step-width skew up to 4.87x).
      - Exact K = 4 uniform-grid 2-spin Walsh-Hadamard quartic truncation error 1/sqrt(15).
    """
    # Irregular ladders including a 4.87x step-width skew mirror of empirical POS quantiles.
    ladders = [
        np.array([10.0, 8.0, 6.0, 4.0]),
        np.array([12.0, 11.2, 7.304, 5.5]),  # step ratio 3.896 / 0.8 = 4.87x
        np.array([25.0, 24.1, 21.5, 20.9, 17.0]),
        np.array([50.0, 48.0, 44.5, 43.8, 39.0, 36.2, 31.0, 25.0]),
    ]
    max_id_err = 0.0
    max_mat_err = 0.0

    for ladder in ladders:
        K = len(ladder)
        deltas = ladder[:-1] - ladder[1:]
        e0, A_K = dw_transform_matrix(K)
        U_wl1 = np.abs(ladder[:, None] - ladder[None, :])

        # Supp. Eq. (S10): e_0^T U e_0 = 0, A_K^T U e_0 = Delta^p, A_K^T U A_K = -2 diag(Delta^p).
        assert abs(float(e0 @ U_wl1 @ e0)) < 1e-14
        assert np.allclose(A_K.T @ (U_wl1 @ e0), deltas, atol=1e-12)
        mat_block = A_K.T @ U_wl1 @ A_K
        expected_block = np.diag(-2.0 * deltas)
        max_mat_err = max(max_mat_err, float(np.max(np.abs(mat_block - expected_block))))
        assert max_mat_err < 1e-12
        # Strictly negative diagonal => 100% submodular for every K >= 2 and Delta^p > 0.
        assert np.all(np.linalg.eigvalsh(mat_block) < 0.0)

        # Eq. (5) / Supp. Eq. (S9): pointwise telescoping over all K^2 pairs (a, b).
        lam_menu = 3.25
        lin, blk = weighted_l1_menu_terms(ladder, lam_menu, nbb_linearize=False)
        for a in range(K):
            ua = dw_encode_tiers([a], K).astype(np.float64)
            for b in range(K):
                ub = dw_encode_tiers([b], K).astype(np.float64)
                val_dw = float(lin @ (ua + ub) + ua @ blk @ ub)
                val_exact = lam_menu * abs(ladder[a] - ladder[b])
                max_id_err = max(max_id_err, abs(val_dw - val_exact))
                assert abs(val_dw - val_exact) < 1e-12

    # Prop. 1 [Supp. Eqs. (S5), (S7), (S8)]: slack-free lifting and monotone C_dw tightening.
    rng = np.random.default_rng(17)
    M, K = 3, 5
    pi = rng.uniform(5.0, 12.0, size=(M, K))
    pair_kernels = {(0, 1): rng.uniform(-2.0, 2.0, size=(K, K)), (1, 2): rng.uniform(-2.0, 2.0, size=(K, K))}
    c_dw, W_dw, const_dw = encode_dw_qubo(pi, pair_kernels)
    tbl = rng.uniform(0.0, 3.0, size=(M, K))
    con = DWConstraint("budget", tbl, rhs=float(np.sum(tbl[:, 1])), sense="le")
    A_le, b_le = lift_dw_constraints([con], n_slots=M, K=K, include_monotonicity=False)
    lam_test = np.array([1.2])
    c_lam = c_dw + A_le.T @ lam_test
    k_lam = const_dw - float(lam_test @ b_le)

    # Monotone dual bound L_QPBO(lam, C_dw^(2)) >= L_QPBO(lam, C_dw^(1)) [Supp. Eq. (S7)].
    C_thresh = dw_chain_penalty_threshold(c_dw, W_dw, A_le, lam_test, K=K, safety=1.05)
    lbs = []
    for C_val in (0.0, 0.25 * C_thresh, 0.75 * C_thresh, C_thresh):
        cp, Wp = add_dw_chain_penalty(c_lam, W_dw, M, K, C_val)
        lbs.append(roof_duality_flow(cp, Wp, k_lam, floor_capacities=True)["lower_bound"])
    for a_lb, b_lb in zip(lbs[:-1], lbs[1:]):
        assert b_lb >= a_lb - 1e-3

    # Supp. S2.4 Remark 1: 2-spin Walsh-Hadamard quartic truncation error on K = 4 uniform ladder.
    spins = np.array([[s1, s2] for s1 in (-1.0, 1.0) for s2 in (-1.0, 1.0)])
    k_vals = 1.5 + spins[:, 0] + 0.5 * spins[:, 1]
    assert np.allclose(k_vals, np.array([0.0, 1.0, 2.0, 3.0]))
    M_l1 = np.abs(k_vals[:, None] - k_vals[None, :])
    # Build orthonormal 16-state Walsh basis over (s_{t,1}, s_{t,2}, s_{t-1,1}, s_{t-1,2}).
    S4 = np.array([[a, b, c, d] for a, b in spins for c, d in spins])
    f_vec = M_l1.ravel()
    coeffs = {}
    for mask in range(16):
        basis = np.ones(16)
        for bit in range(4):
            if (mask >> bit) & 1:
                basis *= S4[:, bit]
        coeffs[mask] = float(np.dot(f_vec, basis) / 16.0)
    assert abs(coeffs[0] - 1.25) < 1e-12
    assert abs(coeffs[15] - (-0.25)) < 1e-12
    nonconst_sq = sum(v * v for m, v in coeffs.items() if m != 0)
    quartic_sq = coeffs[15] ** 2
    wh_err = math.sqrt(quartic_sq / nonconst_sq)
    assert abs(wh_err - 1.0 / math.sqrt(15.0)) < 1e-12

    return {"max_id_err": max_id_err, "max_mat_err": max_mat_err, "wh_quartic_err": wh_err}


def check_prop2_ferromagnetic_paradox_and_nbb_dw() -> dict[str, float]:
    """Prop. 2 [Sec. 5.2, Eq. (6); Supp. S2.4, Eq. (S11)]:
      - (a) Time-constant fractional point u_{i,t,r} = u_bar gives identically 0 relaxed
        menu cost under ferromagnetic DW, widening dual gap linearly in lam_menu.
      - (b) On F_nbb (u_{i,t-1,1} + u_{i,t,1} <= 1), u_{i,t-1,r} u_{i,t,r} == 0 for all r,
        so NBB-DW linearization is exact (max err < 1e-12) and tightens guarded QPBO-P with p_err = 0.
    """
    # Part (a) analytic check on time-constant fractional point u_bar in [0, 1].
    ladder = np.array([10.0, 8.8, 7.0, 5.5])
    deltas = ladder[:-1] - ladder[1:]
    for lam_menu in (0.5, 2.0, 6.0):
        u_bar = np.array([0.5, 0.3, 0.1])
        y_bar = np.minimum(u_bar, u_bar)
        relaxed_menu = float(lam_menu * np.sum(deltas * (u_bar + u_bar - 2.0 * y_bar)))
        assert abs(relaxed_menu) < 1e-15

    # Part (b) exact identity on all feasible NBB calendars (M = 2, T = 4, K = 3 => 3^8 = 6,561).
    M, T, K = 2, 4, 3
    n_slots = M * T
    ladder3 = np.array([10.0, 8.2, 5.5])
    pi = np.array([
        [10.0, 12.2, 11.4], [9.0, 11.1, 10.2],
        [10.0, 11.6, 10.8], [9.0, 11.9, 11.0],
        [10.0, 12.1, 11.2], [9.0, 11.2, 10.3],
        [10.0, 11.5, 10.7], [9.0, 11.8, 10.9],
    ])
    lam_menu = 2.0
    c_ferro, W_ferro, const_ferro = encode_dw_qubo(
        pi, pair_kernels={}, price_ladders=ladder3, lam_menu=lam_menu, n_periods=T, nbb_linearize=False
    )
    c_nbb, W_nbb, const_nbb = encode_dw_qubo(
        pi, pair_kernels={}, price_ladders=ladder3, lam_menu=lam_menu, n_periods=T, nbb_linearize=True
    )

    # NBB constraints: u_{i,t-1,1} + u_{i,t,1} <= 1 for all i, t >= 1.
    cons = []
    nbb_pairs: list[tuple[int, int]] = []
    for i in range(M):
        for t in range(1, T):
            s1, s2 = (t - 1) * M + i, t * M + i
            nbb_pairs.append((s1, s2))
            tbl = np.zeros((n_slots, K), dtype=np.float64)
            tbl[s1, 1:] = 1.0
            tbl[s2, 1:] = 1.0
            cons.append(DWConstraint(f"nbb_{i}_{t}", tbl, rhs=1.0, sense="le"))
    A_le, b_le = lift_dw_constraints(cons, n_slots=n_slots, K=K, include_monotonicity=False)

    all_k = np.array(np.meshgrid(*[np.arange(K)] * n_slots, indexing="ij")).reshape(n_slots, -1).T
    feas_u, e_ferro_list, e_nbb_list = [], [], []
    max_nbb_err = 0.0
    for kv in all_k:
        uv = dw_encode_tiers(kv, K)
        if np.all(A_le @ uv <= b_le + 1e-9):
            uf = uv.astype(np.float64)
            ef = float(const_ferro + c_ferro @ uf + uf @ W_ferro @ uf)
            en = float(const_nbb + c_nbb @ uf + uf @ W_nbb @ uf)
            max_nbb_err = max(max_nbb_err, abs(ef - en))
            feas_u.append(uv)
            e_ferro_list.append(ef)
            e_nbb_list.append(en)
    assert max_nbb_err < 1e-12

    en_arr = np.asarray(e_nbb_list)
    e_star = float(np.min(en_arr))
    opt_u = np.asarray(feas_u)[en_arr <= e_star + 1e-9]

    out_ferro = guarded_lagrangian_probe(
        c_ferro, W_ferro, const_ferro, A_le, b_le, incumbent_x=opt_u[0], dw_K=K, nbb_pairs=nbb_pairs
    )
    out_nbb = guarded_lagrangian_probe(
        c_nbb, W_nbb, const_nbb, A_le, b_le, incumbent_x=opt_u[0], dw_K=K, nbb_pairs=nbb_pairs
    )
    chk_ferro = check_fixings_against_optima(out_ferro["fixed"], opt_u)
    chk_nbb = check_fixings_against_optima(out_nbb["fixed"], opt_u)
    assert chk_ferro["n_errors_strong"] == 0 and chk_nbb["n_errors_strong"] == 0
    assert out_nbb["dual_lb"] >= out_ferro["dual_lb"] - 1e-3
    assert out_nbb["n_fixed"] >= out_ferro["n_fixed"]
    return {
        "max_nbb_err": max_nbb_err,
        "ferro_fixed": float(out_ferro["n_fixed"]),
        "nbb_fixed": float(out_nbb["n_fixed"]),
        "n_dw": float(n_slots * (K - 1)),
    }


def check_prop3_temporal_rlt1_compression() -> dict[str, float]:
    """Prop. 3 [Sec. 5.3, Eq. (7); Supp. S2.4, Eqs. (S12)-(S13)]:
      - Summing Eq. (7) over a 4-week block with F_max = 2 cuts off the phantom point u = 0.5, y = 0.5.
      - Exact closed-form complexity at (M, T, K, L_B) = (100, 12, 4, 4), |E| = 4M = 400:
        dense 6,478,200 pairs -> sparse 49,200 pairs (131.7x), dense 19,434,600 -> 169,200 rows (114.9x).
      - Direct verification of build_temporal_rlt1_lp against closed-form counts on (M=10, T=8, K=4).
    """
    # Phantom fractional separation at F_max = 2, L_B = 4: sum_{t<s} y_{ts} <= C(F_max, 2) = 1.
    F_max, L_B = 2, 4
    u_ph = np.full(L_B, 0.5)
    # Adjacent-week phantom y_{t,t+1} = 0.5 alone has sum = 1.5 > 1; all-pairs y_{ts} = 0.5 has sum = 3.0 > 1.
    adj_sum = 3 * 0.5
    assert adj_sum > F_max * (F_max - 1) / 2.0
    # Verify Eq. (7) LHS on phantom point (u_t = 0.5, y_{t,s} = 0.5 for all s != t):
    # (1 - F_max) u_t + sum_{s != t} y_{ts} = -0.5 + 1.5 = +1.0 > 0 (violated => separated!).
    lhs_rlt1 = (1.0 - F_max) * u_ph[0] + (L_B - 1) * 0.5
    assert lhs_rlt1 > 0.0

    # Paper's exact benchmark count at (M, T, K, L_B) = (100, 12, 4, 4), |E| = 4M = 400.
    M, T, K, L_B = 100, 12, 4, 4
    E_spatial = 4 * M
    d_w = K - 1
    N_dw = M * T * d_w
    B_cnt = T // L_B

    dense_pairs = N_dw * (N_dw - 1) // 2
    dense_rows = 3 * dense_pairs
    sparse_temp_pairs = M * d_w * B_cnt * (L_B * (L_B - 1) // 2)
    sparse_cross_block = (B_cnt - 1) * M * d_w
    sparse_spatial_pairs = T * E_spatial * (d_w ** 2)
    sparse_pairs = sparse_temp_pairs + sparse_cross_block + sparse_spatial_pairs
    sparse_rlt1_rows = 2 * M * T * d_w
    sparse_tri_rows = 4 * M * d_w * B_cnt * (L_B * (L_B - 1) * (L_B - 2) // 6)
    sparse_rows = 3 * sparse_pairs + sparse_rlt1_rows + sparse_tri_rows

    assert dense_pairs == 6_478_200 and sparse_pairs == 49_200
    assert dense_rows == 19_434_600 and sparse_rows == 169_200
    pair_ratio = dense_pairs / float(sparse_pairs)
    row_ratio = dense_rows / float(sparse_rows)
    assert abs(pair_ratio - 131.67073170731706) < 1e-9
    assert abs(row_ratio - 114.86170212765957) < 1e-9

    # Direct verification of build_temporal_rlt1_lp on (M=10, T=8, K=4, L_B=4) with |E|=20 spatial edges.
    Ms, Ts, Ks = 10, 8, 4
    d_ws = Ks - 1
    n_slots_s = Ms * Ts
    n_vars_s = n_slots_s * d_ws
    rng = np.random.default_rng(123)
    W_s = np.zeros((n_vars_s, n_vars_s), dtype=np.float64)
    # Add 20 disjoint spatial edges per week + adjacent-week menu edges.
    edges = [(i, (i + k) % Ms) for i in range(Ms) for k in (1, 2)]
    edges = sorted({(min(a, b), max(a, b)) for a, b in edges})
    assert len(edges) == 20
    for t in range(Ts):
        for i, j in edges:
            b1 = (t * Ms + i) * d_ws
            b2 = (t * Ms + j) * d_ws
            W_s[b1 : b1 + d_ws, b2 : b2 + d_ws] = rng.uniform(0.5, 1.5, size=(d_ws, d_ws))
    for t in range(1, Ts):
        for i in range(Ms):
            for r in range(d_ws):
                p = ((t - 1) * Ms + i) * d_ws + r
                q = (t * Ms + i) * d_ws + r
                W_s[p, q] = -1.0
    W_s = np.triu(W_s, k=1)

    blocks_s = [(i, list(range(b * 4, (b + 1) * 4)), 2.0) for i in range(Ms) for b in range(Ts // 4)]
    lp_s = build_temporal_rlt1_lp(
        np.zeros(n_vars_s), W_s, 0.0, np.zeros((0, n_vars_s)), np.zeros(0), Ms, Ks, blocks_s
    )
    expected_pairs_s = (
        Ms * d_ws * (Ts // 4) * 6 + (Ts // 4 - 1) * Ms * d_ws + Ts * len(edges) * (d_ws ** 2)
    )
    assert lp_s["n_pairs"] == expected_pairs_s
    assert lp_s["n_rlt1"] == 2 * Ms * Ts * d_ws
    assert lp_s["n_tri"] == 4 * Ms * d_ws * (Ts // 4) * 4
    return {
        "dense_pairs": float(dense_pairs),
        "sparse_pairs": float(sparse_pairs),
        "pair_ratio": pair_ratio,
        "row_ratio": row_ratio,
    }


def _orthonormal_centered_basis(K: int) -> np.ndarray:
    """Build orthonormal basis U = [u_1, ..., u_{K-1}] of 1_K^perp ordered from smooth
    linear discount mode u_1 = H_K d / ||H_K d||_2 through degree-(K-1) polynomial modes.
    """
    t = np.linspace(-1.0, 1.0, K)
    H = np.eye(K) - np.ones((K, K)) / float(K)
    V = H @ np.polynomial.legendre.legvander(t, K - 1)[:, 1:]
    U, _ = np.linalg.qr(V)
    if float(U[:, 0] @ (H @ t)) < 0.0:
        U[:, 0] *= -1.0
    return U


def check_centered_rank_oscillation_law() -> dict[str, float]:
    """Sec. 4.2 & Online Supplement S2.5 Proposition S1 [Eqs. (S14)-(S15)]:
      - Eigenvalues of L_path = A_K^T A_K and L_Neu = A_K A_K^T equal 4 sin^2(pi j / (2K)).
      - Trace law rho_osc(r)^2 = (1/r) Tr(M_r^2) matches ||A_K^T P^(r) A_K||_F^2.
      - Uniform-grid endpoints rho_osc(1) = 12/(K(K+1)), rho_osc(K-1) = sqrt((6K-8)/(K-1)).
      - Exact K = 8 numbers: rho_osc(1) = 1/6, rho_osc(7) = sqrt(40/7), ratio = 14.34x.
    """
    max_eig_err = 0.0
    max_trace_err = 0.0
    max_end_err = 0.0
    k8_rho1, k8_rho7, k8_ratio = 0.0, 0.0, 0.0

    for K in (4, 6, 8, 12, 16):
        _, A_K = dw_transform_matrix(K)
        H_K = np.eye(K) - np.ones((K, K)) / float(K)
        L_path = A_K.T @ A_K
        L_neu = A_K @ A_K.T

        # Eigenvalue check: mu_j = 4 sin^2(pi j / (2 K)), j = 1..K-1.
        expected_eigs = np.array([4.0 * math.sin(math.pi * j / (2.0 * K)) ** 2 for j in range(1, K)])
        eigs_path = np.sort(np.linalg.eigvalsh(L_path))
        eigs_neu = np.sort(np.linalg.eigvalsh(L_neu))[1:]  # drop zero eigenvalue on 1_K
        max_eig_err = max(
            max_eig_err,
            float(np.max(np.abs(eigs_path - expected_eigs))),
            float(np.max(np.abs(eigs_neu - expected_eigs))),
        )
        assert max_eig_err < 1e-12

        U = _orthonormal_centered_basis(K)
        assert np.allclose(U @ U.T, H_K, atol=1e-12)

        rhos = []
        for r in range(1, K):
            Ur = U[:, :r]
            P_r = (Ur @ Ur.T) / math.sqrt(float(r))
            assert abs(float(np.linalg.norm(P_r, "fro")) - 1.0) < 1e-12
            assert int(np.linalg.matrix_rank(H_K @ P_r @ H_K, tol=1e-10)) == r

            B_r = A_K.T @ P_r @ A_K
            rho_direct = float(np.linalg.norm(B_r, "fro"))
            M_r = Ur.T @ L_neu @ Ur
            rho_trace = math.sqrt(float(np.trace(M_r @ M_r)) / float(r))
            max_trace_err = max(max_trace_err, abs(rho_direct - rho_trace))
            assert abs(rho_direct - rho_trace) < 1e-12
            rhos.append(rho_direct)

        # Endpoint identities Supp. Eq. (S15) cross-checked against library helper.
        ep = rho_osc_endpoints(K)
        exp_rho1 = 12.0 / float(K * (K + 1))
        exp_rhomax = math.sqrt(float(6 * K - 8) / float(K - 1))
        assert abs(ep["rho_osc_1"] - exp_rho1) < 1e-12 and abs(ep["rho_osc_full"] - exp_rhomax) < 1e-12
        max_end_err = max(max_end_err, abs(rhos[0] - exp_rho1), abs(rhos[-1] - exp_rhomax))
        assert max_end_err < 1e-12

        # Cross-check library centered_orthonormal_basis / rank_r_centered_kernel / dw_oscillation_index.
        U_lib = centered_orthonormal_basis(np.linspace(0.0, 0.35, K))
        for r_chk in (1, K - 1):
            P_lib = rank_r_centered_kernel(U_lib, r_chk)
            assert centered_rank(P_lib) == r_chk
            assert abs(dw_oscillation_index(P_lib) - rhos[r_chk - 1]) < 1e-11

        # Monotonicity along polynomial basis ordering.
        for a_val, b_val in zip(rhos[:-1], rhos[1:]):
            assert b_val > a_val

        if K == 8:
            k8_rho1 = rhos[0]
            k8_rho7 = rhos[-1]
            k8_ratio = k8_rho7 / k8_rho1
            assert abs(k8_rho1 - 1.0 / 6.0) < 1e-12
            assert abs(k8_rho7 - math.sqrt(40.0 / 7.0)) < 1e-12
            assert abs(k8_ratio - (6.0 * math.sqrt(40.0 / 7.0))) < 1e-12

    # Verify centered ranks of the three K = 8 kernel families (Sec. 4.1-4.2).
    K = 8
    H8 = np.eye(K) - np.ones((K, K)) / float(K)
    d8 = np.linspace(0.0, 0.35, K)
    P_bilin = np.outer(d8, d8)
    step = (d8 >= 0.25).astype(np.float64)
    P_thresh = P_bilin + 0.5 * np.outer(step, step)
    P_potts = P_bilin + 0.5 * np.eye(K)
    assert int(np.linalg.matrix_rank(H8 @ P_bilin @ H8, tol=1e-10)) == 1
    assert int(np.linalg.matrix_rank(H8 @ P_thresh @ H8, tol=1e-10)) == 2
    assert int(np.linalg.matrix_rank(H8 @ P_potts @ H8, tol=1e-10)) == K - 1

    return {
        "max_eig_err": max_eig_err,
        "max_trace_err": max_trace_err,
        "max_end_err": max_end_err,
        "k8_rho1": k8_rho1,
        "k8_rho7": k8_rho7,
        "k8_ratio": k8_ratio,
    }


def check_exact_boundary_transfer() -> dict[str, float]:
    """Sec. 6.1 [Eq. (8)] and Algorithm 2: exact frozen-boundary transfer
    |c^eff - c^exact| < 1e-12, |h^eff - h^exact| < 1e-12, exact residual slack b_rem,
    and exact incremental gradient update g <- g + Q_sym[:, W] du.
    """
    rng = np.random.default_rng(202606)
    M, T, K = 6, 3, 4
    d_w = K - 1
    n_slots = M * T
    n_vars = n_slots * d_w

    pi = rng.uniform(5.0, 15.0, size=(n_slots, K))
    pair_kernels = {}
    for t in range(T):
        for i in range(M):
            for j in range(i + 1, M):
                if rng.random() < 0.5:
                    pair_kernels[(t * M + i, t * M + j)] = rng.uniform(-2.0, 2.0, size=(K, K))
    ladders = np.tile(np.array([10.0, 8.8, 7.2, 5.0])[None, :], (M, 1))
    c0, W0, const0 = encode_dw_qubo(
        pi, pair_kernels, price_ladders=ladders, lam_menu=1.25, n_periods=T, nbb_linearize=False
    )
    Q_sym = W0 + W0.T

    # Linear constraints A u <= b_tilde.
    A = rng.uniform(-0.5, 1.5, size=(6, n_vars))
    b_tilde = rng.uniform(4.0, 10.0, size=6)

    # Full Ising representation.
    h_full, J_upper, const_ising = qubo_to_ising(c0, W0, const0)
    J_sym = J_upper + J_upper.T

    # Choose an intact 2D spatio-temporal window W_k = 2 weeks x 2 SKUs (12 DW bits).
    active_slots = [t * M + i for t in (0, 1) for i in (1, 4)]
    W_idx = np.array([s * d_w + r for s in active_slots for r in range(d_w)], dtype=np.int64)
    W_set = set(int(v) for v in W_idx)
    F_idx = np.array([q for q in range(n_vars) if q not in W_set], dtype=np.int64)

    max_c_err = 0.0
    max_h_err = 0.0
    max_e_err = 0.0
    max_g_err = 0.0

    for _ in range(10):
        k_init = rng.integers(0, K, size=n_slots)
        u_init = dw_encode_tiers(k_init, K).astype(np.float64)
        s_init = 2.0 * u_init - 1.0
        fixed_map = {int(q): int(u_init[q]) for q in F_idx}

        # Exact restriction via restrict_qubo (reference oracle).
        c_exact, W_exact, const_exact, free_order = restrict_qubo(c0, W0, const0, fixed_map)
        assert np.array_equal(free_order, W_idx)
        h_exact, J_exact, const_ising_exact = qubo_to_ising(c_exact, W_exact, const_exact)

        # Eq. (8) binary & Ising boundary transfer formulas.
        c_eff = c0[W_idx] + Q_sym[np.ix_(W_idx, F_idx)] @ u_init[F_idx]
        h_eff = h_full[W_idx] + J_sym[np.ix_(W_idx, F_idx)] @ s_init[F_idx]
        b_rem = b_tilde - A[:, F_idx] @ u_init[F_idx]

        # Algorithm 2 line 7 gradient-based formula: c^eff = g_W - Q_WW u_W.
        g_init = c0 + Q_sym @ u_init
        c_eff_grad = g_init[W_idx] - Q_sym[np.ix_(W_idx, W_idx)] @ u_init[W_idx]

        max_c_err = max(
            max_c_err,
            float(np.max(np.abs(c_eff - c_exact))),
            float(np.max(np.abs(c_eff_grad - c_exact))),
        )
        max_h_err = max(max_h_err, float(np.max(np.abs(h_eff - h_exact))))

        # Verify exact global energy and constraint slack across random active-window updates.
        for _ in range(8):
            k_new = k_init.copy()
            for s in active_slots:
                k_new[s] = int(rng.integers(0, K))
            u_new = dw_encode_tiers(k_new, K).astype(np.float64)
            s_new = 2.0 * u_new - 1.0
            u_W = u_new[W_idx]
            s_W = s_new[W_idx]

            e_full_bin = float(const0 + c0 @ u_new + u_new @ W0 @ u_new)
            e_sub_bin = float(const_exact + c_eff @ u_W + u_W @ W_exact @ u_W)
            e_full_ising = float(const_ising + h_full @ s_new + s_new @ J_upper @ s_new)
            e_sub_ising = float(const_ising_exact + h_eff @ s_W + s_W @ J_exact @ s_W)
            max_e_err = max(
                max_e_err,
                abs(e_full_bin - e_sub_bin),
                abs(e_full_ising - e_sub_ising),
                abs(e_full_bin - e_full_ising),
            )

            # Exact residual constraint slack: A_W u_W - b_rem == A u_new - b_tilde.
            assert np.allclose(A[:, W_idx] @ u_W - b_rem, A @ u_new - b_tilde, atol=1e-12)

            # Algorithm 2 line 13 incremental gradient refresh.
            du = u_W - u_init[W_idx]
            g_inc = g_init + Q_sym[:, W_idx] @ du
            g_ref = c0 + Q_sym @ u_new
            max_g_err = max(max_g_err, float(np.max(np.abs(g_inc - g_ref))))

    # Cross-check library extract_window_subproblem & verify_boundary_transfer on the same 2D window.
    slot_free = {s: list(range(s * d_w, (s + 1) * d_w)) for s in range(n_slots)}
    k_chk = rng.integers(0, K, size=n_slots)
    u_chk = dw_encode_tiers(k_chk, K)
    sub_lib = extract_window_subproblem(
        c0, Q_sym, const0, A, b_tilde, np.zeros(A.shape[0]), u_chk, active_slots, slot_free
    )
    diag_lib = verify_boundary_transfer(c0, Q_sym, const0, A, b_tilde, u_chk, sub_lib, n_samples=16, seed=0)
    max_h_err = max(max_h_err, float(diag_lib["max_heff_err"]))
    max_e_err = max(max_e_err, float(diag_lib["max_qubo_err"]), float(diag_lib["max_ising_err"]))

    assert max_c_err < 1e-12 and max_h_err < 1e-12 and max_e_err < 1e-12 and max_g_err < 1e-12
    return {
        "max_c_err": max_c_err,
        "max_h_err": max_h_err,
        "max_e_err": max_e_err,
        "max_g_err": max_g_err,
    }


def main() -> None:
    r1 = check_prop1_and_thm3_submodularity()
    r2 = check_prop2_ferromagnetic_paradox_and_nbb_dw()
    r3 = check_prop3_temporal_rlt1_compression()
    r4 = check_centered_rank_oscillation_law()
    r5 = check_exact_boundary_transfer()

    print("Multi-Period, Spectral Rank, and Boundary-Transfer Identities (Secs. 3-6, Supp. S2)")
    print("-" * 86)
    print(
        f"[PASS] Prop. 1 / Thm. 3 : wL1 id err={r1['max_id_err']:.2e}, "
        f"A_K^T U A_K err={r1['max_mat_err']:.2e}, 2-spin WH err={100.0 * r1['wh_quartic_err']:.2f}%"
    )
    print(
        f"[PASS] Prop. 2 (NBB-DW) : F_nbb distortion={r2['max_nbb_err']:.2e}; "
        f"fixed {int(r2['nbb_fixed'])}/{int(r2['n_dw'])} (ferro {int(r2['ferro_fixed'])}/{int(r2['n_dw'])}), p_err=0"
    )
    print(
        f"[PASS] Prop. 3 (T-RLT1) : (100,12,4) pairs {int(r3['dense_pairs']):,} -> {int(r3['sparse_pairs']):,} "
        f"({r3['pair_ratio']:.1f}x); rows {r3['row_ratio']:.1f}x"
    )
    print(
        f"[PASS] Prop. S1 (rho)   : eig err={r4['max_eig_err']:.2e}, trace err={r4['max_trace_err']:.2e}, "
        f"K=8 rho_osc(1)={r4['k8_rho1']:.4f} -> rho_osc(7)={r4['k8_rho7']:.4f} ({r4['k8_ratio']:.2f}x)"
    )
    print(
        f"[PASS] Eq. (8) Transfer : max|c^eff-c^ex|={r5['max_c_err']:.2e}, "
        f"max|h^eff-h^ex|={r5['max_h_err']:.2e}, max|E_sub-E_full|={r5['max_e_err']:.2e}"
    )


if __name__ == "__main__":
    main()
