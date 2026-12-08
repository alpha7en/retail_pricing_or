"""Unit tests for floor-capacity roof duality, guarded Lagrangian QPBO-P persistence,
pure-halo no-go bounds, and sparse Temporal RLT-1 probing (Sec. 3.4, Sec. 5.2-5.3,
Appendix B; Lemma 1, Thm. 1-2, Prop. 1-3, Alg. 1).
"""
from __future__ import annotations

import numpy as np
import pytest

from retail_pricing_or import (
    ConstrainedBQP,
    DWConstraint,
    LinearConstraint,
    build_temporal_rlt1_lp,
    check_fixings_against_optima,
    dw_encode_tiers,
    encode_dw_qubo,
    exact_bruteforce_bqp,
    guarded_lagrangian_probe,
    lift_dw_constraints,
    propagate_linear_bounds,
    pure_halo_no_go_bounds,
    restrict_qubo,
    roof_duality_flow,
    temporal_rlt1_probe,
)


def test_restrict_qubo_exact_energy_preservation() -> None:
    """Restricting a subset of binary variables preserves exact QUBO energy on all free states."""
    rng = np.random.default_rng(5)
    n = 6
    c = rng.normal(0.0, 3.0, size=n)
    W = np.triu(rng.normal(0.0, 2.0, size=(n, n)), k=1)
    const = 4.2
    fixed = {1: 1, 4: 0}
    c_sub, W_sub, k_sub, free = restrict_qubo(c, W, const, fixed)

    for mask in range(1 << len(free)):
        x_sub = np.array([(mask >> i) & 1 for i in range(len(free))], dtype=np.float64)
        x_full = np.zeros(n, dtype=np.float64)
        for idx, val in fixed.items():
            x_full[idx] = float(val)
        x_full[free] = x_sub
        e_full = float(const + c @ x_full + x_full @ W @ x_full)
        e_sub = float(k_sub + c_sub @ x_sub + x_sub @ W_sub @ x_sub)
        assert abs(e_full - e_sub) < 1e-12


def test_lemma1_floor_lower_bound_and_submodular_exactness() -> None:
    """Lemma 1 [Eq. (3), Eq. (B.1)]: floor-capacity lower bound never overshoots E*."""
    rng = np.random.default_rng(31)
    for _ in range(10):
        n = 6
        r = rng.normal(0.0, 5.0, size=n)
        Q = np.triu(rng.normal(0.0, 4.0, size=(n, n)), k=1)
        bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[])
        bf = exact_bruteforce_bqp(bqp)
        res = roof_duality_flow(bqp.c_min, bqp.W_min_upper, 0.0, floor_capacities=True)
        assert res["lower_bound"] <= bf["E_star"] + res["fp_margin"]

    # Purely submodular (W <= 0) must match E* tightly.
    bqp_sub = ConstrainedBQP(
        r=np.array([1.2, -0.5, 2.0, 0.8]),
        Q_upper=np.triu(np.full((4, 4), 1.5), k=1),
        constraints=[],
    )
    bf_sub = exact_bruteforce_bqp(bqp_sub)
    res_sub = roof_duality_flow(bqp_sub.c_min, bqp_sub.W_min_upper, 0.0, floor_capacities=True)
    assert abs(res_sub["lower_bound"] - bf_sub["E_star"]) < 1e-4


def test_theorem1_guards_reject_invalid_inputs_and_preserve_zero_error() -> None:
    """Theorem 1 guards (i)-(iv): reject infeasible incumbent or negative lam; zero error on valid calls."""
    bqp = ConstrainedBQP(
        r=np.array([3.0, 2.5, 1.0, -1.0]),
        Q_upper=np.array([
            [0.0, -1.5, 0.5, 0.0],
            [0.0, 0.0, -0.5, 0.2],
            [0.0, 0.0, 0.0, 0.3],
            [0.0, 0.0, 0.0, 0.0],
        ]),
        constraints=[LinearConstraint("slots", np.ones(4), 2.0, "le")],
    )
    bf = exact_bruteforce_bqp(bqp)
    A_le, b_le = bqp.standard_le_matrix()

    with pytest.raises(ValueError, match="Guard \\(i\\)"):
        guarded_lagrangian_probe(bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=[1, 1, 1, 0])

    with pytest.raises(ValueError, match="Guard \\(ii\\)"):
        guarded_lagrangian_probe(
            bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=bf["x_star"], lam=[-0.5]
        )

    out = guarded_lagrangian_probe(bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=bf["x_star"])
    chk = check_fixings_against_optima(out["fixed"], bf["opt_states"])
    assert chk["n_errors_strong"] == 0 and chk["any_opt_survives"]


def test_theorem2_no_go_bounds_and_zero_fixings() -> None:
    """Theorem 2 [Sec. 3.4]: K_6 pure halo yields G_Lag = A(n-A)Q_bar/2 and 0/6 fixings in No-Go Zone."""
    n, A, r_bar, q_bar = 6, 3, 1.0, 2.0
    bqp = ConstrainedBQP(
        r=np.full(n, r_bar),
        Q_upper=np.triu(np.full((n, n), q_bar), k=1),
        constraints=[LinearConstraint("slots", np.ones(n), float(A), "le")],
    )
    F_star = A * r_bar + 0.5 * A * (A - 1) * q_bar
    F_all = bqp.eval_profit(np.ones(n))
    thm2 = pure_halo_no_go_bounds(F_star, F_all, w_all=float(n), budget=float(A))
    assert abs(thm2["gap_lower_bound"] - 0.5 * A * (n - A) * q_bar) < 1e-12
    assert thm2["lam_low"] < thm2["lam_cross"] < thm2["lam_high"]

    A_le, b_le = bqp.standard_le_matrix()
    x_inc = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    out = guarded_lagrangian_probe(
        bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=x_inc, lam=[thm2["lam_cross"]]
    )
    assert out["n_fixed"] == 0


def test_propagate_linear_bounds_dw_and_budget() -> None:
    """Exact domain propagation enforces DW monotonicity and linear capacity bounds."""
    # M=2, K=4 => 6 DW bits: slot 0 = (0,1,2), slot 1 = (3,4,5).
    A_le = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])  # at most 1 promoted SKU
    b_le = np.array([1.0])
    fixed = {1: 1}  # slot 0 has k_0 >= 2 => forces u_{0,1}=1 => forces u_{1,1}=0 => forces u_{1,2}=u_{1,3}=0
    changed = propagate_linear_bounds(6, A_le, b_le, fixed, dw_K=4)
    assert changed
    assert fixed == {0: 1, 1: 1, 3: 0, 4: 0, 5: 0}


def test_sparse_temporal_rlt1_probe_zero_error_on_monthly_cap() -> None:
    """Sec. 5.3 [Eq. (7), Prop. 3]: Temporal RLT-1 LP fixes monthly-cap calendar with zero error."""
    M, T, K = 2, 4, 3
    d_w = K - 1
    n_slots = M * T
    ladder = np.array([10.0, 8.5, 7.0], dtype=np.float64)
    pi = np.array([
        [10.0, 11.8, 11.2], [9.5, 10.6, 9.8],
        [10.0, 10.2, 9.5],  [9.5, 11.9, 11.4],
        [10.0, 11.7, 11.0], [9.5, 9.9, 9.1],
        [10.0, 9.8, 9.0],   [9.5, 11.5, 11.1],
    ])
    c_dw, W_dw, const_dw = encode_dw_qubo(
        pi, pair_kernels={}, price_ladders=ladder, lam_menu=1.5, n_periods=T, nbb_linearize=False
    )

    # Monthly cap: sum_{t=0..3} u_{i,t,1} <= 2 for each SKU i.
    cons = []
    for i in range(M):
        tbl = np.zeros((n_slots, K), dtype=np.float64)
        for t in range(T):
            tbl[t * M + i, 1:] = 1.0
        cons.append(DWConstraint(f"mcap_{i}", tbl, rhs=2.0, sense="le"))
    A_le, b_le = lift_dw_constraints(cons, n_slots=n_slots, K=K, include_monotonicity=True)
    monthly_blocks = [(i, list(range(T)), 2.0) for i in range(M)]

    # Exact brute-force over all 3^8 = 6561 tier schedules.
    all_k = np.array(np.meshgrid(*[np.arange(K)] * n_slots, indexing="ij")).reshape(n_slots, -1).T
    feas_u, energies = [], []
    for kv in all_k:
        uv = dw_encode_tiers(kv, K)
        if np.all(A_le @ uv <= b_le + 1e-9):
            feas_u.append(uv)
            uf = uv.astype(np.float64)
            energies.append(float(const_dw + c_dw @ uf + uf @ W_dw @ uf))
    en = np.asarray(energies)
    e_star = float(np.min(en))
    opt_u = np.asarray(feas_u)[en <= e_star + 1e-9]

    lp_info = build_temporal_rlt1_lp(c_dw, W_dw, const_dw, A_le, b_le, M, K, monthly_blocks)
    assert lp_info["n_rlt1"] == 2 * M * T * d_w
    assert lp_info["n_tri"] == 4 * M * d_w * 4  # C(4,3) = 4 triples per (SKU, r)

    out = temporal_rlt1_probe(
        c_dw, W_dw, const_dw, A_le, b_le, M, K, monthly_blocks, incumbent_u=opt_u[0]
    )
    chk = check_fixings_against_optima(out["fixed"], opt_u)
    assert chk["n_errors_strong"] == 0 and chk["any_opt_survives"]
    assert out["root_lp_lb"] <= e_star + 1e-7
    assert out["n_fixed"] > 0
