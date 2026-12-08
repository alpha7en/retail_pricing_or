"""Numerical verification of Lemma 1, Theorem 1 (Sec. 3.4, Appendix B), and all five
adversarial guard counterexamples 1A-1E (Online Supplement S2.1, Table S2.1):

  - Lemma 1: Safe floor-capacity roof-duality lower bound [Eq. (3), Eq. (B.1)]
    and nearest-integer rounding overshoot up to +|E_cut| / (4 S_cap).
  - Theorem 1: Guarded Lagrangian QPBO-P and batch simultaneity under signed
    retail couplings and tied global optima (binary BQP and DW+m).
  - Counterexample 1A: Positive duality-gap failure of naive QPBO(L(.; lam* +- eps)).
  - Counterexample 1B: Nearest-integer rounding overshoot (+0.007237 at S_cap=100;
    +0.023026 at S_cap=76) falsely fixing x_1 = 0 vs safe floor-capacity bound.
  - Counterexample 1C: Non-strict (>=) batch contradiction on tied optima (1,0), (0,1).
  - Counterexample 1D: False pruning under infeasible incumbent or negative lambda < 0.
  - Counterexample 1E: Floored residual-graph cut inversion on a purely submodular
    network (m = 0), declaring (1,1,1) vs unique optimum (0,0,0), resolved by probing.

Exits 0 iff every check and exact numerical identity passes.
Usage: python -I experiments/checks/theorem1_counterexamples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retail_pricing_or import (
    ConstrainedBQP,
    DWConstraint,
    LinearConstraint,
    check_fixings_against_optima,
    dw_encode_tiers,
    encode_dw_qubo,
    exact_bruteforce_bqp,
    guarded_lagrangian_probe,
    lift_dw_constraints,
    pure_halo_no_go_bounds,
    restrict_qubo,
    roof_duality_flow,
)


def check_lemma1_floor_lower_bound() -> dict[str, float]:
    """Lemma 1 (Appendix B, Eq. (B.1)): floor capacities certify LB <= min_x E(x) across
    random signed BQPs and scales, whereas nearest-integer rounding can overshoot.
    """
    rng = np.random.default_rng(2026)
    max_floor_violation = 0.0
    n_checked = 0

    for n in (4, 6, 8):
        for _ in range(15):
            r = rng.normal(0.0, 15.0, size=n)
            Q = np.triu(rng.normal(0.0, 10.0, size=(n, n)), k=1)
            bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[])
            bf = exact_bruteforce_bqp(bqp)
            E_star = bf["E_star"]
            for s_cap in (100, 1000, 10000):
                res = roof_duality_flow(
                    bqp.c_min, bqp.W_min_upper, 0.0, floor_capacities=True, fixed_scale=s_cap
                )
                viol = res["lower_bound"] - E_star - res["fp_margin"]
                max_floor_violation = max(max_floor_violation, viol)
                assert viol <= 0.0, f"Lemma 1 violated: LB={res['lower_bound']} > E*={E_star}"
                n_checked += 1

    # Tight submodular rounding-overshoot witness: 5 pairs with u = M + 0.55 / S_cap.
    S_cap = 100
    w, u_val = 200.0, 50.0 + 0.55 / S_cap
    n_pairs = 5
    c = np.zeros(2 * n_pairs)
    W = np.zeros((2 * n_pairs, 2 * n_pairs))
    for p in range(n_pairs):
        a, b = 2 * p, 2 * p + 1
        c[a], c[b], W[a, b] = w - u_val, w + u_val, -2.0 * w
    res_rnd = roof_duality_flow(c, W, 0.0, floor_capacities=False, fixed_scale=S_cap)
    res_flr = roof_duality_flow(c, W, 0.0, floor_capacities=True, fixed_scale=S_cap)
    # Exact E* = 0; each pair has 2 cut arcs contributing +0.45 / S_cap under rounding.
    assert res_rnd["lower_bound"] > 0.0
    assert res_rnd["lower_bound"] <= (2 * n_pairs) / (4.0 * S_cap) + 1e-12
    assert res_flr["lower_bound"] <= 0.0
    return {
        "n_checked": n_checked,
        "max_floor_violation": max_floor_violation,
        "rounding_overshoot_witness": res_rnd["lower_bound"],
        "floor_witness": res_flr["lower_bound"],
    }


def check_theorem1_batch_persistence() -> dict[str, int]:
    """Theorem 1 (Sec. 3.4, Eqs. (3)-(4)): strong persistence (p_err = 0) and simultaneous
    batch safety across signed constrained binary BQPs and multi-level DW+m instances.
    """
    rng = np.random.default_rng(7)
    total_fixed_bin = 0
    total_errors = 0

    for seed in range(12):
        n = 8
        r = rng.uniform(-2.0, 10.0, size=n)
        Q = np.triu(rng.uniform(-4.0, 4.0, size=(n, n)) * (rng.random((n, n)) < 0.35), k=1)
        w = rng.integers(1, 5, size=n).astype(float)
        con1 = LinearConstraint("budget", w, float(np.floor(0.5 * np.sum(w))), "le")
        con2 = LinearConstraint("slots", np.ones(n), 4.0, "le")
        bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[con1, con2])
        bf = exact_bruteforce_bqp(bqp)
        A_le, b_le = bqp.standard_le_matrix()

        out = guarded_lagrangian_probe(
            bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=bf["x_star"]
        )
        chk = check_fixings_against_optima(out["fixed"], bf["opt_states"])
        assert chk["n_errors_strong"] == 0 and chk["any_opt_survives"], f"Seed {seed} failed: {chk}"
        total_fixed_bin += chk["n_fixed"]
        total_errors += chk["n_errors_strong"]

    # Multi-level DW+m check (M = 4, K = 4, N_DW = 12) against exact 4^4 = 256 enumeration.
    M, K = 4, 4
    discounts = np.array([0.0, 0.10, 0.20, 0.30])
    pi = np.array([
        [10.0, 11.4, 11.8, 10.2],
        [9.0, 9.6, 10.5, 9.8],
        [8.5, 9.1, 8.8, 7.5],
        [11.0, 12.6, 13.0, 11.5],
    ])
    pair_kernels = {
        (0, 1): -4.0 * np.outer(discounts, discounts),
        (1, 2): 3.0 * np.outer(discounts, discounts),
        (2, 3): -3.5 * np.outer(discounts, discounts),
    }
    c_dw, W_dw, const_dw = encode_dw_qubo(pi, pair_kernels)
    promo_table = np.tile(np.array([[0.0, 1.0, 1.0, 1.0]]), (M, 1))
    disc_table = np.tile(discounts[None, :], (M, 1))
    cons_dw = [
        DWConstraint("promo_cap", promo_table, rhs=2.0, sense="le"),
        DWConstraint("disc_budget", disc_table, rhs=0.45, sense="le"),
    ]
    A_dw, b_dw = lift_dw_constraints(cons_dw, n_slots=M, K=K, include_monotonicity=False)

    # Brute-force all K^M valid tier profiles.
    all_k = np.array(np.meshgrid(*[np.arange(K)] * M, indexing="ij")).reshape(M, -1).T
    feas_u, profits = [], []
    for kv in all_k:
        uv = dw_encode_tiers(kv, K)
        if np.all(A_dw @ uv <= b_dw + 1e-9):
            feas_u.append(uv)
            p_val = sum(pi[i, kv[i]] for i in range(M)) + sum(
                P[kv[i], kv[j]] for (i, j), P in pair_kernels.items()
            )
            profits.append(p_val)
    profits_arr = np.asarray(profits)
    f_star = float(np.max(profits_arr))
    opt_u = np.asarray(feas_u)[profits_arr >= f_star - 1e-9]

    out_dw = guarded_lagrangian_probe(
        c_dw, W_dw, const_dw, A_dw, b_dw, incumbent_x=opt_u[0], dw_K=K
    )
    chk_dw = check_fixings_against_optima(out_dw["fixed"], opt_u)
    assert chk_dw["n_errors_strong"] == 0 and chk_dw["any_opt_survives"]
    assert chk_dw["n_fixed"] > 0
    return {
        "binary_fixed": total_fixed_bin,
        "dw_fixed": chk_dw["n_fixed"],
        "errors": total_errors + chk_dw["n_errors_strong"],
    }


def check_counterexample_1a() -> dict[str, object]:
    """Counterexample 1A (Supp. S2.1): naive QPBO(L(x; lam* +- 0.01)) fixes 4/4 falsely."""
    n = 4
    r = np.ones(n, dtype=np.float64)
    Q = np.triu(np.full((n, n), 2.0), k=1)
    con = LinearConstraint("slots", np.ones(n), 2.0, "le")
    bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[con])
    bf = exact_bruteforce_bqp(bqp)
    assert abs(bf["F_star"] - 4.0) < 1e-12
    assert len(bf["opt_states"]) == 6

    F_all = bqp.eval_profit(np.ones(n))
    assert abs(F_all - 16.0) < 1e-12
    thm2 = pure_halo_no_go_bounds(bf["F_star"], F_all, w_all=4.0, budget=2.0)
    lam_star = thm2["lam_cross"]
    assert abs(lam_star - 4.0) < 1e-12
    assert abs(thm2["gap_lower_bound"] - 4.0) < 1e-12

    A_le, b_le = bqp.standard_le_matrix()
    res_hi = roof_duality_flow(
        bqp.c_min + A_le.T @ np.array([lam_star + 0.01]),
        bqp.W_min_upper,
        -float((lam_star + 0.01) * b_le[0]),
    )
    res_lo = roof_duality_flow(
        bqp.c_min + A_le.T @ np.array([lam_star - 0.01]),
        bqp.W_min_upper,
        -float((lam_star - 0.01) * b_le[0]),
    )
    chk_hi = check_fixings_against_optima(res_hi["residual_fixed"], bf["opt_states"])
    chk_lo = check_fixings_against_optima(res_lo["residual_fixed"], bf["opt_states"])
    assert chk_hi["n_fixed"] == 4 and all(v == 0 for v in res_hi["residual_fixed"].values())
    assert chk_hi["p_err_strong"] == 1.0 and not chk_hi["any_opt_survives"]
    assert chk_lo["n_fixed"] == 4 and all(v == 1 for v in res_lo["residual_fixed"].values())
    assert chk_lo["p_err_strong"] == 1.0 and not chk_lo["any_opt_survives"]

    guarded = guarded_lagrangian_probe(
        bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=bf["x_star"], lam=[lam_star]
    )
    chk_g = check_fixings_against_optima(guarded["fixed"], bf["opt_states"])
    assert chk_g["n_fixed"] == 0 and chk_g["n_errors_strong"] == 0 and chk_g["any_opt_survives"]
    return {"naive_hi_fixed": chk_hi["n_fixed"], "naive_lo_fixed": chk_lo["n_fixed"], "guarded_fixed": chk_g["n_fixed"]}


def check_counterexample_1b() -> dict[str, float]:
    """Counterexample 1B (Supp. S2.1): nearest-integer rounding overshoot falsely fixes x_1 = 0."""
    n = 12
    w_pair, u0, delta = 80000.0, 50000.0, 0.65 / 76.0
    r = np.zeros(n, dtype=np.float64)
    Q = np.zeros((n, n), dtype=np.float64)
    r[0], r[1] = 0.001, -10.0
    for p in range(1, 6):
        a, b = 2 * p, 2 * p + 1
        Q[a, b] = 2.0 * w_pair
        r[a] = -(w_pair - u0)
        r[b] = -(w_pair + u0)
        Q[0, a] = +delta
        Q[0, b] = -delta

    con = LinearConstraint("trivial", np.ones(n), float(n), "le")
    bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[con])
    bf = exact_bruteforce_bqp(bqp)
    assert len(bf["opt_states"]) == 32
    assert abs(bf["E_star"] - (-0.001)) < 1e-12
    assert bool(np.all(bf["opt_states"][:, 0] == 1))
    assert bool(np.all(bf["opt_states"][:, 1] == 0))

    x_inc = np.zeros(n, dtype=np.int64)
    E_ub = bqp.eval_energy(x_inc)
    assert abs(E_ub) < 1e-12

    c0, W0, k0, _ = restrict_qubo(bqp.c_min, bqp.W_min_upper, 0.0, {0: 0})
    c1, W1, k1, _ = restrict_qubo(bqp.c_min, bqp.W_min_upper, 0.0, {0: 1})

    # Clamped default scale S_cap = 100 (matches Supp. S2.1 Example 1B).
    r0_rnd = roof_duality_flow(c0, W0, k0, floor_capacities=False)
    r1_rnd = roof_duality_flow(c1, W1, k1, floor_capacities=False)
    r1_flr = roof_duality_flow(c1, W1, k1, floor_capacities=True)
    assert r1_rnd["scale_cap"] == 100 and r1_flr["scale_cap"] == 100

    expected_rnd_100 = -0.001 + 5.0 * (1.0 / 100.0 - delta)
    expected_flr_100 = -0.001 - 5.0 * delta
    assert abs(r0_rnd["lower_bound"] - 0.0) < 1e-9
    assert abs(r1_rnd["lower_bound"] - expected_rnd_100) < 1e-9
    assert abs(r1_flr["lower_bound"] - expected_flr_100) < 1e-9
    overshoot_100 = r1_rnd["lower_bound"] - bf["E_star"]
    assert abs(overshoot_100 - 0.007236842105263157) < 1e-9
    # Unguarded rounding sees LB_rnd(x_0=1) = +0.006237 > E_UB = 0.0 and falsely fixes x_0 = 0.
    assert r1_rnd["lower_bound"] > E_ub + 1e-4 and not (r0_rnd["lower_bound"] > E_ub + 1e-4)

    # Also verify unclamped scale S_cap = 76 cited in Supp. S2.1 Example 1B.
    r1_rnd_76 = roof_duality_flow(c1, W1, k1, floor_capacities=False, fixed_scale=76)
    expected_rnd_76 = -0.001 + 5.0 * (1.0 / 76.0 - delta)
    assert abs(r1_rnd_76["lower_bound"] - expected_rnd_76) < 1e-9
    assert abs((r1_rnd_76["lower_bound"] - bf["E_star"]) - 0.023026315789473683) < 1e-9

    A_le, b_le = bqp.standard_le_matrix()
    guarded = guarded_lagrangian_probe(
        bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=x_inc, lam=[0.0]
    )
    chk_g = check_fixings_against_optima(guarded["fixed"], bf["opt_states"])
    assert 0 not in guarded["fixed"] and chk_g["n_errors_strong"] == 0 and chk_g["any_opt_survives"]
    return {
        "lb_rnd_100": r1_rnd["lower_bound"],
        "overshoot_100": overshoot_100,
        "lb_flr_100": r1_flr["lower_bound"],
        "lb_rnd_76": r1_rnd_76["lower_bound"],
    }


def check_counterexample_1c() -> dict[str, int]:
    """Counterexample 1C (Supp. S2.1): non-strict (>=) pruning destroys tied optima (1,0) and (0,1)."""
    r = np.array([5.0, 5.0])
    Q = np.array([[0.0, -10.0], [0.0, 0.0]])
    con = LinearConstraint("slots", np.ones(2), 1.0, "le")
    bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[con])
    bf = exact_bruteforce_bqp(bqp)
    E_ub = bf["E_star"]
    assert abs(E_ub - (-5.0)) < 1e-12 and len(bf["opt_states"]) == 2

    lbs: dict[tuple[int, int], float] = {}
    for i in (0, 1):
        for val in (0, 1):
            ci, Wi, ki, _ = restrict_qubo(bqp.c_min, bqp.W_min_upper, 0.0, {i: val})
            lbs[(i, val)] = roof_duality_flow(ci, Wi, ki, floor_capacities=True)["lower_bound"]
            assert abs(lbs[(i, val)] - (-5.0)) < 1e-12

    nonstrict_fixed = {i: 0 for i in (0, 1) if lbs[(i, 1)] >= E_ub - 1e-9}
    chk_ns = check_fixings_against_optima(nonstrict_fixed, bf["opt_states"])
    assert nonstrict_fixed == {0: 0, 1: 0}
    assert chk_ns["p_err_strong"] == 1.0 and not chk_ns["any_opt_survives"]

    A_le, b_le = bqp.standard_le_matrix()
    guarded = guarded_lagrangian_probe(
        bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=bf["x_star"], lam=[0.0]
    )
    chk_g = check_fixings_against_optima(guarded["fixed"], bf["opt_states"])
    assert chk_g["n_fixed"] == 0 and chk_g["n_errors_strong"] == 0 and chk_g["any_opt_survives"]
    return {"nonstrict_fixed": chk_ns["n_fixed"], "guarded_fixed": chk_g["n_fixed"]}


def check_counterexample_1d() -> dict[str, float]:
    """Counterexample 1D (Supp. S2.1): infeasible incumbent or negative lambda < 0 falsely prunes x_1* = 1."""
    # Part (i): infeasible incumbent (1, 1, 0) with valid lambda = 2.6.
    bqp1 = ConstrainedBQP(
        r=np.array([3.0, 2.5, 2.0]),
        Q_upper=np.zeros((3, 3)),
        constraints=[LinearConstraint("slots", np.ones(3), 1.0, "le")],
    )
    bf1 = exact_bruteforce_bqp(bqp1)
    assert np.array_equal(bf1["x_star"], np.array([1, 0, 0])) and abs(bf1["E_star"] - (-3.0)) < 1e-12
    A1, b1 = bqp1.standard_le_matrix()
    x_infeas = np.array([1, 1, 0])
    E_ub_infeas = bqp1.eval_energy(x_infeas)
    assert abs(E_ub_infeas - (-5.5)) < 1e-12

    c_v = bqp1.c_min + A1.T @ np.array([2.6])
    k_v = -float(2.6 * b1[0])
    c1, W1, k1, _ = restrict_qubo(c_v, bqp1.W_min_upper, k_v, {0: 1})
    lb_infeas = roof_duality_flow(c1, W1, k1, floor_capacities=True)["lower_bound"]
    assert abs(lb_infeas - (-3.0)) < 1e-12 and lb_infeas > E_ub_infeas + 1e-6

    rejected_infeas = False
    try:
        guarded_lagrangian_probe(bqp1.c_min, bqp1.W_min_upper, 0.0, A1, b1, incumbent_x=x_infeas, lam=[2.6])
    except ValueError:
        rejected_infeas = True
    assert rejected_infeas

    # Part (ii): feasible incumbent (1, 0, 0) with invalid negative lambda = -3.0 < 0.
    bqp2 = ConstrainedBQP(
        r=np.array([2.0, -5.0, -5.0]),
        Q_upper=np.zeros((3, 3)),
        constraints=[LinearConstraint("slots", np.ones(3), 2.0, "le")],
    )
    bf2 = exact_bruteforce_bqp(bqp2)
    assert np.array_equal(bf2["x_star"], np.array([1, 0, 0])) and abs(bf2["E_star"] - (-2.0)) < 1e-12
    A2, b2 = bqp2.standard_le_matrix()
    c_neg = bqp2.c_min + A2.T @ np.array([-3.0])
    k_neg = -float(-3.0 * b2[0])
    c2, W2, k2, _ = restrict_qubo(c_neg, bqp2.W_min_upper, k_neg, {0: 1})
    lb_neg = roof_duality_flow(c2, W2, k2, floor_capacities=True)["lower_bound"]
    assert abs(lb_neg - 1.0) < 1e-12 and lb_neg > bf2["E_star"] + 1e-6

    rejected_neg_lam = False
    try:
        guarded_lagrangian_probe(bqp2.c_min, bqp2.W_min_upper, 0.0, A2, b2, incumbent_x=bf2["x_star"], lam=[-3.0])
    except ValueError:
        rejected_neg_lam = True
    assert rejected_neg_lam

    # Valid guarded calls on both instances retain zero error.
    g1 = guarded_lagrangian_probe(bqp1.c_min, bqp1.W_min_upper, 0.0, A1, b1, incumbent_x=bf1["x_star"], lam=[2.6])
    g2 = guarded_lagrangian_probe(bqp2.c_min, bqp2.W_min_upper, 0.0, A2, b2, incumbent_x=bf2["x_star"], lam=[0.0])
    assert check_fixings_against_optima(g1["fixed"], bf1["opt_states"])["n_errors_strong"] == 0
    assert check_fixings_against_optima(g2["fixed"], bf2["opt_states"])["n_errors_strong"] == 0
    return {"lb_infeas": lb_infeas, "lb_neg_lam": lb_neg}


def check_counterexample_1e() -> dict[str, float]:
    """Counterexample 1E (Remark 2, Supp. S2.1): floored residual-graph copy inverts unique
    optimum (0,0,0) to (1,1,1) on a purely submodular network (m = 0), while probing has 0 errors.
    """
    M0, S_cap, w = 10, 100, 50.0
    u1 = 2.0 * M0 + 1.1 / S_cap
    u2 = float(M0) + 0.6 / S_cap
    u3 = u2

    c = np.array([2.0 * w - u1, w + u2, w + u3], dtype=np.float64)
    W = np.array([[0.0, -2.0 * w, -2.0 * w], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    bqp = ConstrainedBQP(r=-c, Q_upper=-W, constraints=[])
    bf = exact_bruteforce_bqp(bqp)

    assert len(bf["opt_states"]) == 1 and np.array_equal(bf["x_star"], np.array([0, 0, 0]))
    assert abs(bf["E_star"] - 0.0) < 1e-12
    assert abs(bqp.eval_energy(np.array([1, 1, 1])) - (0.1 / S_cap)) < 1e-12

    flow = roof_duality_flow(c, W, 0.0, floor_capacities=True, fixed_scale=S_cap)
    assert flow["flow_value"] == 4 * S_cap * M0
    assert abs(flow["lower_bound"] - (-1.1 / S_cap)) < 1e-12
    assert flow["lower_bound"] < bf["E_star"]

    # Unguarded floor-copy declares (1, 1, 1) strongly persistent (p_err = 1.0).
    chk_raw = check_fixings_against_optima(flow["residual_fixed"], bf["opt_states"])
    assert flow["residual_fixed"] == {0: 1, 1: 1, 2: 1}
    assert chk_raw["p_err_strong"] == 1.0 and not chk_raw["any_opt_survives"]

    # Guarded opposite-branch probing makes zero false fixings.
    A_empty, b_empty = bqp.standard_le_matrix()
    guarded = guarded_lagrangian_probe(
        c, W, 0.0, A_empty, b_empty, incumbent_x=bf["x_star"], fixed_scale=S_cap
    )
    chk_g = check_fixings_against_optima(guarded["fixed"], bf["opt_states"])
    assert chk_g["n_errors_strong"] == 0 and chk_g["any_opt_survives"]
    return {
        "scalar_floor_lb": flow["lower_bound"],
        "e_111": bqp.eval_energy(np.array([1, 1, 1])),
        "raw_residual_p_err": chk_raw["p_err_strong"],
        "guarded_errors": float(chk_g["n_errors_strong"]),
    }


def main() -> None:
    lem1 = check_lemma1_floor_lower_bound()
    thm1 = check_theorem1_batch_persistence()
    ce1a = check_counterexample_1a()
    ce1b = check_counterexample_1b()
    ce1c = check_counterexample_1c()
    ce1d = check_counterexample_1d()
    ce1e = check_counterexample_1e()

    print("Lemma 1 and Theorem 1 Verification (Sec. 3.4, Appendix B, Online Supplement S2.1)")
    print("-" * 82)
    print(
        f"[PASS] Lemma 1   : {lem1['n_checked']} floor checks (max viol={lem1['max_floor_violation']:.2e}); "
        f"round witness={lem1['rounding_overshoot_witness']:+.5f} vs floor={lem1['floor_witness']:+.5f}"
    )
    print(
        f"[PASS] Theorem 1 : binary fixed={thm1['binary_fixed']}, DW+m fixed={thm1['dw_fixed']}, "
        f"strong errors={thm1['errors']} (p_err=0.00%)"
    )
    print(
        f"[PASS] Ex. 1A    : naive fixed {ce1a['naive_hi_fixed']}/4 (lam*+eps) and {ce1a['naive_lo_fixed']}/4 "
        f"(lam*-eps) [p_err=1.0]; guarded fixed {ce1a['guarded_fixed']}/4 [p_err=0.0]"
    )
    print(
        f"[PASS] Ex. 1B    : S_cap=100 LB_rnd={ce1b['lb_rnd_100']:+.6f} (overshoot={ce1b['overshoot_100']:+.6f}) "
        f"vs LB_floor={ce1b['lb_flr_100']:+.6f}; S_cap=76 LB_rnd={ce1b['lb_rnd_76']:+.6f}"
    )
    print(
        f"[PASS] Ex. 1C    : non-strict fixed {ce1c['nonstrict_fixed']}/2 [p_err=1.0]; "
        f"strict guarded fixed {ce1c['guarded_fixed']}/2 [p_err=0.0]"
    )
    print(
        f"[PASS] Ex. 1D    : infeas. inc. LB={ce1d['lb_infeas']:+.1f} > -5.5, "
        f"neg. lam LB={ce1d['lb_neg_lam']:+.1f} > -2.0; guarded rejects both"
    )
    print(
        f"[PASS] Ex. 1E    : floor-copy residual p_err={ce1e['raw_residual_p_err']:.1f} "
        f"(LB={ce1e['scalar_floor_lb']:+.4f} < E* < E(1,1,1)={ce1e['e_111']:+.4f}); "
        f"guarded probing errors={int(ce1e['guarded_errors'])}"
    )


if __name__ == "__main__":
    main()
