"""Unit tests for Domain-Wall encoding, slack-free constraint lifting, weighted L1
menu-cost submodularity, and Ising conversion (Sec. 3.1, Sec. 3.4, Sec. 5.1-5.2;
Prop. 1, Thm. 3, Prop. 2).
"""
from __future__ import annotations

import numpy as np
import pytest

from retail_pricing_or import (
    ConstrainedBQP,
    DWConstraint,
    LinearConstraint,
    add_dw_chain_penalty,
    compute_dr_ising,
    dw_chain_penalty_threshold,
    dw_chain_violations,
    dw_decode_tiers,
    dw_encode_tiers,
    dw_transform_matrix,
    encode_dw_qubo,
    exact_bruteforce_bqp,
    lift_dw_constraints,
    qubo_to_ising,
    weighted_l1_menu_terms,
)


def test_dw_bijection_roundtrip_and_invalid_chain() -> None:
    """Eq. (2): z = e_0 + A_K u bijects valid chains U_DW with tiers {0..K-1}."""
    for K in (2, 4, 8):
        e0, A_K = dw_transform_matrix(K)
        tiers = np.arange(K, dtype=np.int64)
        u = dw_encode_tiers(tiers, K)
        decoded = dw_decode_tiers(u, K)
        assert decoded is not None and np.array_equal(decoded, tiers)
        assert dw_chain_violations(u, K) == 0.0

        # Verify z_k = e_0 + A_K u_k equals standard basis vector e_k.
        U = u.reshape(K, K - 1)
        for k in range(K):
            z_k = e0 + A_K @ U[k]
            expected = np.zeros(K, dtype=np.float64)
            expected[k] = 1.0
            assert np.allclose(z_k, expected, atol=1e-12)

    # Broken chain u = (0, 1, 0) at K = 4 must fail decode and have P_DW = 1.
    u_bad = np.array([0, 1, 0], dtype=np.int64)
    assert dw_decode_tiers(u_bad, K=4) is None
    assert abs(dw_chain_violations(u_bad, K=4) - 1.0) < 1e-12


def test_slack_free_dw_constraint_lifting_abel_summation() -> None:
    """Prop. 1 / Supp. Eq. (S5): exact slack-free Abel summation lifting of separable constraints."""
    M, K = 5, 4
    rng = np.random.default_rng(11)
    tier_table = rng.uniform(0.0, 5.0, size=(M, K))
    rhs = float(np.sum(tier_table[:, 1]))
    con = DWConstraint("markdown_budget", tier_table, rhs=rhs, sense="le")
    A_le, b_le = lift_dw_constraints([con], n_slots=M, K=K, include_monotonicity=True)

    # 1 constraint row + M*(K-2) monotonicity rows.
    assert A_le.shape == (1 + M * (K - 2), M * (K - 1))

    for _ in range(30):
        k_vec = rng.integers(0, K, size=M)
        u_vec = dw_encode_tiers(k_vec, K)
        exact_lhs = sum(float(tier_table[i, k_vec[i]]) for i in range(M))
        lifted_lhs = float(A_le[0] @ u_vec) + con.base_const
        assert abs(lifted_lhs - exact_lhs) < 1e-12
        # Monotonicity rows A_mono u <= 0 must hold for every valid DW vector.
        assert np.all(A_le[1:] @ u_vec <= 1e-12)


def test_weighted_l1_irregular_ladder_exact_and_submodular() -> None:
    """Thm. 3 [Eq. (5); Supp. Eqs. (S9)-(S10)] and Prop. 2(b) [Eq. (6)] on irregular ladders."""
    ladder = np.array([10.0, 9.2, 7.1, 6.8, 4.0], dtype=np.float64)
    K = len(ladder)
    lam_menu = 2.75
    lin, blk = weighted_l1_menu_terms(ladder, lam_menu, nbb_linearize=False)

    # Strictly diagonal negative block => 100% submodular.
    deltas = ladder[:-1] - ladder[1:]
    assert np.allclose(blk, np.diag(-2.0 * lam_menu * deltas), atol=1e-12)
    assert np.all(np.diag(blk) < 0.0)

    # Exact identity over all K^2 pairs (a, b).
    for a in range(K):
        ua = dw_encode_tiers([a], K).astype(np.float64)
        for b in range(K):
            ub = dw_encode_tiers([b], K).astype(np.float64)
            quad_val = float(lin @ (ua + ub) + ua @ blk @ ub)
            exact_val = lam_menu * abs(ladder[a] - ladder[b])
            assert abs(quad_val - exact_val) < 1e-12

    # NBB linearization Prop. 2(b) [Eq. (6)]: exact on F_nbb (a == 0 or b == 0).
    lin_nbb, blk_nbb = weighted_l1_menu_terms(ladder, lam_menu, nbb_linearize=True)
    assert np.all(blk_nbb == 0.0)
    for a in range(K):
        ua = dw_encode_tiers([a], K).astype(np.float64)
        for b in range(K):
            if a > 0 and b > 0:
                continue
            ub = dw_encode_tiers([b], K).astype(np.float64)
            nbb_val = float(lin_nbb @ (ua + ub))
            assert abs(nbb_val - lam_menu * abs(ladder[a] - ladder[b])) < 1e-12

    with pytest.raises(ValueError):
        weighted_l1_menu_terms([5.0, 5.0, 4.0], 1.0)


def test_encode_dw_qubo_and_chain_penalty_threshold() -> None:
    """Eqs. (1)-(2) and Prop. 1 [Supp. Eq. (S8)]: exact energy match and invalid-chain dominance."""
    M, K = 3, 5
    rng = np.random.default_rng(19)
    pi = rng.uniform(5.0, 12.0, size=(M, K))
    pair_kernels = {
        (0, 1): rng.uniform(-2.0, 2.0, size=(K, K)),
        (1, 2): rng.uniform(-2.0, 2.0, size=(K, K)),
    }
    c_dw, W_dw, const_dw = encode_dw_qubo(pi, pair_kernels)

    # Check exact energy E_0(u) = -Pi(k) on random valid profiles.
    for _ in range(25):
        k_vec = rng.integers(0, K, size=M)
        u = dw_encode_tiers(k_vec, K).astype(np.float64)
        e_qubo = float(const_dw + c_dw @ u + u @ W_dw @ u)
        profit = sum(pi[i, k_vec[i]] for i in range(M)) + sum(
            pair_kernels[(i, j)][k_vec[i], k_vec[j]] for (i, j) in pair_kernels
        )
        assert abs(e_qubo - (-profit)) < 1e-11

    # Chain penalty threshold Supp. Eq. (S8) makes any 1-break chain strictly worse than valid states.
    A_empty = np.zeros((0, M * (K - 1)), dtype=np.float64)
    C_dw = dw_chain_penalty_threshold(c_dw, W_dw, A_empty, np.zeros(0), K=K, safety=1.05)
    assert C_dw > 0.0
    c_pen, W_pen = add_dw_chain_penalty(c_dw, W_dw, M, K, C_dw)
    # Invalid chain on slot 0: u_0 = (0, 0, 1, 1) -> Hamming distance 2 = floor((K-1)/2) to (0,0,0,0) or (1,1,1,1).
    u_invalid = np.zeros(M * (K - 1), dtype=np.float64)
    u_invalid[2] = 1.0
    u_invalid[3] = 1.0
    u_valid_0 = np.zeros_like(u_invalid)
    e_inv = float(const_dw + c_pen @ u_invalid + u_invalid @ W_pen @ u_invalid)
    e_val = float(const_dw + c_pen @ u_valid_0 + u_valid_0 @ W_pen @ u_valid_0)
    assert e_inv > e_val


def test_qubo_to_ising_and_exact_bruteforce() -> None:
    """Ising conversion E_Ising(2x - 1) == E_QUBO(x) and exact brute-force optimum enumeration."""
    rng = np.random.default_rng(101)
    n = 6
    r = rng.uniform(-2.0, 5.0, size=n)
    Q = np.triu(rng.uniform(-3.0, 3.0, size=(n, n)), k=1)
    con = LinearConstraint("slots", np.ones(n), 3.0, "le")
    bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[con], const_offset=1.25)

    h, J_upper, const_ising = qubo_to_ising(bqp.c_min, bqp.W_min_upper, -bqp.const_offset)
    assert compute_dr_ising(h, J_upper) >= 1.0

    for mask in range(1 << n):
        x = np.array([(mask >> i) & 1 for i in range(n)], dtype=np.float64)
        s = 2.0 * x - 1.0
        e_qubo = bqp.eval_energy(x)
        e_ising = float(const_ising + h @ s + s @ J_upper @ s)
        assert abs(e_qubo - e_ising) < 1e-11

    bf = exact_bruteforce_bqp(bqp)
    assert bqp.is_feasible(bf["x_star"])
    assert abs(bqp.eval_profit(bf["x_star"]) - bf["F_star"]) < 1e-12
