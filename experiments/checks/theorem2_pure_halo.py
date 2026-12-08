"""Numerical verification of Theorem 2 (Sec. 3.4, Online Supplement S2.2, Eqs. (S1)-(S4)):

  - Part 1: Unconstrained (m = 0) submodular exactness, general pure-halo duality-gap
    lower bound G_Lag >= max_{S: w(S) > B} (B / w(S)) F(S) - F* [Eqs. (S1)-(S2)], and
    exact homogeneous K_n formula G_Lag(A) = A(n - A) Q_bar / 2 [Eq. (S3)].
  - Part 2: Single-multiplier No-Go Zone [lam_low, lam_high] forcing strictly 0/n
    guarded QPBO-P fixings across homogeneous K_n and heterogeneous pure-halo instances.
  - Part 3: Exact invariance of Padberg triangle inequalities on K_n (G_tri = G_Lag)
    via the feasible fractional witness x_i = y_{ij} = A/n, contrasted with exact gap
    closure by first-level RLT-1 inequalities sum_{j != i} y_{ij} <= (A - 1) x_i
    [Eq. (S4)] giving G_RLT1 = 0.

Exits 0 iff every check and exact numerical identity passes.
Usage: python -I experiments/checks/theorem2_pure_halo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import highspy
import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retail_pricing_or import (
    ConstrainedBQP,
    LinearConstraint,
    check_fixings_against_optima,
    exact_bruteforce_bqp,
    guarded_lagrangian_probe,
    optimize_lagrangian_dual_bundle,
    pure_halo_no_go_bounds,
    restrict_qubo,
    roof_duality_flow,
)


def _make_homogeneous_kn(n: int, r_bar: float, q_bar: float, A: int) -> ConstrainedBQP:
    """Construct homogeneous pure-halo K_n BQP with sum_i x_i <= A."""
    r = np.full(n, r_bar, dtype=np.float64)
    Q = np.triu(np.full((n, n), q_bar, dtype=np.float64), k=1)
    con = LinearConstraint("cardinality", np.ones(n, dtype=np.float64), float(A), "le")
    return ConstrainedBQP(r=r, Q_upper=Q, constraints=[con])


def _solve_bqp_polyhedral_lp(
    r: np.ndarray,
    Q_upper: np.ndarray,
    w: np.ndarray,
    budget: float,
    add_triangles: bool = False,
    add_rlt1: bool = False,
) -> dict[str, float]:
    """Solve maximization LP relaxation over (x, y) in [0, 1] with McCormick inequalities,
    optional Padberg triangle cuts (all 4*C(n,3)), and optional first-level RLT-1 cuts
    x_i (budget - w^T x) >= 0 and (1 - x_i)(budget - w^T x) >= 0 [Eq. (S4)].
    """
    n = len(r)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    p2i = {pq: n + idx for idx, pq in enumerate(pairs)}
    n_tot = n + len(pairs)

    # Maximize r^T x + sum_{i<j} Q_{ij} y_{ij}  <=>  minimize -obj^T z.
    cost = np.zeros(n_tot, dtype=np.float64)
    cost[:n] = -r
    for (i, j), yi in p2i.items():
        cost[yi] = -float(Q_upper[i, j])

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rub: list[float] = []
    rid = 0

    def add_le(ci: list[int], cv: list[float], rhs: float) -> None:
        nonlocal rid
        for cj, vv in zip(ci, cv):
            if abs(vv) > 1e-15:
                rows.append(rid)
                cols.append(int(cj))
                vals.append(float(vv))
        rub.append(float(rhs))
        rid += 1

    # Linear budget constraint w^T x <= budget.
    add_le(list(range(n)), [float(wi) for wi in w], float(budget))

    # McCormick envelope for y_{ij} = x_i x_j.
    for (i, j), yi in p2i.items():
        add_le([yi, i], [1.0, -1.0], 0.0)
        add_le([yi, j], [1.0, -1.0], 0.0)
        add_le([i, j, yi], [1.0, 1.0, -1.0], 1.0)

    # All four Padberg triangle inequalities on every triple (i, j, k).
    if add_triangles:
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    yij, yik, yjk = p2i[(i, j)], p2i[(i, k)], p2i[(j, k)]
                    add_le([i, j, k, yij, yik, yjk], [1.0, 1.0, 1.0, -1.0, -1.0, -1.0], 1.0)
                    add_le([yij, yik, yjk, i], [1.0, 1.0, -1.0, -1.0], 0.0)
                    add_le([yij, yjk, yik, j], [1.0, 1.0, -1.0, -1.0], 0.0)
                    add_le([yik, yjk, yij, k], [1.0, 1.0, -1.0, -1.0], 0.0)

    # First-level RLT-1 cuts: x_i (w^T x - budget) <= 0  [Eq. (S4)]
    # and (1 - x_i)(w^T x - budget) <= 0.
    if add_rlt1:
        for i in range(n):
            ci = [i] + [p2i[(min(i, j), max(i, j))] for j in range(n) if j != i]
            cv = [float(w[i] - budget)] + [float(w[j]) for j in range(n) if j != i]
            add_le(ci, cv, 0.0)

            ci2 = [i]
            cv2 = [float(budget)]
            for j in range(n):
                if j != i:
                    ci2.extend([j, p2i[(min(i, j), max(i, j))]])
                    cv2.extend([float(w[j]), -float(w[j])])
            add_le(ci2, cv2, float(budget))

    A_csc = sparse.csc_matrix((vals, (rows, cols)), shape=(rid, n_tot), dtype=np.float64)
    A_csc.sort_indices()

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)

    lp = highspy.HighsLp()
    lp.num_col_ = int(n_tot)
    lp.num_row_ = int(rid)
    lp.col_cost_ = cost
    lp.col_lower_ = np.zeros(n_tot, dtype=np.float64)
    lp.col_upper_ = np.ones(n_tot, dtype=np.float64)
    lp.row_lower_ = np.full(rid, -highspy.kHighsInf, dtype=np.float64)
    lp.row_upper_ = np.asarray(rub, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A_csc.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A_csc.indices.astype(np.int32)
    lp.a_matrix_.value_ = A_csc.data.astype(np.float64)
    h.passModel(lp)
    h.run()

    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    upper_bound = float(-h.getInfo().objective_function_value)
    return {"upper_bound": upper_bound, "n_rows": float(rid), "n_cols": float(n_tot)}


def check_part1_unconstrained_and_lagrangian_gap() -> dict[str, float]:
    """Theorem 2(1) [Sec. 3.4; Supp. S2.2, Eqs. (S1)-(S3)]:
      - Unconstrained (m = 0) pure-halo BQP is globally submodular and exact under roof duality.
      - On homogeneous K_n (r_bar > 0, Q_bar > 0, integer A in 1..n-1),
        G_Lag(A) = A(n - A) Q_bar / 2 > 0 exactly.
      - On heterogeneous pure-halo instances with weighted budgets w^T x <= B,
        G_Lag >= max_{S: w(S) > B} (B / w(S)) F(S) - F*.
    """
    # Unconstrained m = 0 submodular exactness check.
    rng = np.random.default_rng(202602)
    for _ in range(10):
        n = 8
        r = rng.uniform(-3.0, 3.0, size=n)
        Q = np.triu(rng.uniform(0.0, 2.5, size=(n, n)), k=1)
        bqp_unc = ConstrainedBQP(r=r, Q_upper=Q, constraints=[])
        bf_unc = exact_bruteforce_bqp(bqp_unc)
        flow = roof_duality_flow(bqp_unc.c_min, bqp_unc.W_min_upper, 0.0, floor_capacities=True)
        assert abs(flow["lower_bound"] - bf_unc["E_star"]) < 1e-4
        if len(bf_unc["opt_states"]) == 1:
            A0, b0 = bqp_unc.standard_le_matrix()
            g_unc = guarded_lagrangian_probe(
                bqp_unc.c_min, bqp_unc.W_min_upper, 0.0, A0, b0, incumbent_x=bf_unc["x_star"]
            )
            assert g_unc["n_fixed"] == n

    # Exact homogeneous K_n verification across n in {6, 10, 12} and all A in {1..n-1}.
    max_kn_err = 0.0
    n_kn_cases = 0
    k12_a6_gap = 0.0
    for n, r_bar, q_bar in ((6, 1.5, 2.0), (10, 2.0, 1.5), (12, 1.0, 2.0)):
        for A in range(1, n):
            bqp = _make_homogeneous_kn(n, r_bar, q_bar, A)
            F_star = A * r_bar + 0.5 * A * (A - 1) * q_bar
            F_all = n * r_bar + 0.5 * n * (n - 1) * q_bar
            A_le, b_le = bqp.standard_le_matrix()

            # Analytic crossing multiplier lam_cross = F(V) / n maximizes L_QPBO(lam).
            lam_cross = F_all / float(n)
            flow_opt = roof_duality_flow(
                bqp.c_min + A_le.T @ np.array([lam_cross]),
                bqp.W_min_upper,
                -float(lam_cross * b_le[0]),
                floor_capacities=True,
            )
            bundle = optimize_lagrangian_dual_bundle(
                bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, E_ub=-F_star
            )
            U_dual_exact = -flow_opt["lower_bound"]
            U_dual_bundle = -bundle["dual_lb"]
            G_expected = 0.5 * A * (n - A) * q_bar

            err_exact = abs((U_dual_exact - F_star) - G_expected)
            err_bundle = abs((U_dual_bundle - F_star) - G_expected)
            assert err_exact < 1e-4, f"K_{n} A={A}: exact gap err={err_exact}"
            assert err_bundle < 1e-3, f"K_{n} A={A}: bundle gap err={err_bundle}"
            max_kn_err = max(max_kn_err, err_exact)
            n_kn_cases += 1
            if n == 12 and A == 6:
                k12_a6_gap = U_dual_exact - F_star

    # Heterogeneous pure-halo check of Eq. (S2): G_Lag >= max_{S: w(S) > B} (B/w(S)) F(S) - F*.
    min_slack_s2 = float("inf")
    for _ in range(8):
        n = 8
        r = rng.uniform(0.5, 4.0, size=n)
        Q = np.triu(rng.uniform(0.5, 3.0, size=(n, n)), k=1)
        w = rng.uniform(1.0, 3.0, size=n)
        B = 0.45 * float(np.sum(w))
        bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[LinearConstraint("budget", w, B, "le")])
        bf = exact_bruteforce_bqp(bqp)
        A_le, b_le = bqp.standard_le_matrix()
        bundle = optimize_lagrangian_dual_bundle(
            bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, E_ub=bf["E_star"]
        )
        G_lag = (-bundle["dual_lb"]) - bf["F_star"]

        # Evaluate max_{S: w(S) > B} (B / w(S)) F(S) - F* over all 2^n subsets.
        bits = ((np.arange(1 << n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.float64)
        w_s = bits @ w
        over = w_s > B + 1e-9
        F_s = bits[over] @ r + np.sum((bits[over] @ Q) * bits[over], axis=1)
        rhs_bound = float(np.max((B / w_s[over]) * F_s) - bf["F_star"])
        slack = G_lag - rhs_bound
        assert slack >= -1e-4, f"Eq. (S2) violated: G_Lag={G_lag} < rhs={rhs_bound}"
        min_slack_s2 = min(min_slack_s2, slack)

    return {
        "n_kn_cases": float(n_kn_cases),
        "max_kn_err": max_kn_err,
        "k12_a6_gap": k12_a6_gap,
        "min_slack_s2": min_slack_s2,
    }


def check_part2_no_go_zone() -> dict[str, int]:
    """Theorem 2(2) [Sec. 3.4; Supp. S2.2]: whenever F(V)/w(V) > F*/B, the interval
    [lam_low, lam_high] is non-empty and every lam in [lam_low, lam_high] yields
    strictly 0/n fixings under single-multiplier guarded QPBO-P.
    """
    n_grid_checks = 0
    total_fixed_in_zone = 0

    # Homogeneous K_12 (A = 5) plus heterogeneous weighted pure-halo instances.
    cases: list[tuple[ConstrainedBQP, float, np.ndarray]] = []
    bqp_k12 = _make_homogeneous_kn(12, r_bar=1.0, q_bar=2.0, A=5)
    x_k12 = np.zeros(12, dtype=np.int64)
    x_k12[:5] = 1
    F_star_k12 = bqp_k12.eval_profit(x_k12)
    cases.append((bqp_k12, F_star_k12, x_k12))

    rng = np.random.default_rng(42)
    for _ in range(5):
        n = 8
        r = rng.uniform(0.5, 2.5, size=n)
        Q = np.triu(rng.uniform(1.0, 3.0, size=(n, n)), k=1)
        w = rng.uniform(1.0, 2.5, size=n)
        B = 0.5 * float(np.sum(w))
        bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[LinearConstraint("budget", w, B, "le")])
        bf = exact_bruteforce_bqp(bqp)
        cases.append((bqp, bf["F_star"], bf["x_star"]))

    for bqp, F_star, x_inc in cases:
        A_le, b_le = bqp.standard_le_matrix()
        w_all = float(np.sum(A_le[0]))
        B = float(b_le[0])
        F_all = bqp.eval_profit(np.ones(bqp.n))
        assert F_all / w_all > F_star / B

        bounds = pure_halo_no_go_bounds(F_star, F_all, w_all, B)
        lam_low = bounds["lam_low"]
        lam_cross = bounds["lam_cross"]
        lam_high = bounds["lam_high"]
        assert lam_low < lam_cross < lam_high

        E_ub = -F_star
        lam_grid = np.linspace(lam_low, lam_high, 9)
        for lam_val in lam_grid:
            # Verify both analytic branch inequalities from Supp. S2.2 directly.
            c_lam = bqp.c_min + A_le.T @ np.array([lam_val])
            k_lam = -float(lam_val * B)
            for i in range(bqp.n):
                c0, W0, k0, _ = restrict_qubo(c_lam, bqp.W_min_upper, k_lam, {i: 0})
                c1, W1, k1, _ = restrict_qubo(c_lam, bqp.W_min_upper, k_lam, {i: 1})
                lb0 = roof_duality_flow(c0, W0, k0, floor_capacities=True)["lower_bound"]
                lb1 = roof_duality_flow(c1, W1, k1, floor_capacities=True)["lower_bound"]
                assert lb0 <= E_ub + 1e-8 and lb1 <= E_ub + 1e-8

            res = guarded_lagrangian_probe(
                bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=x_inc, lam=[lam_val]
            )
            assert res["n_fixed"] == 0, f"Unexpected fixing in No-Go Zone at lam={lam_val}"
            total_fixed_in_zone += res["n_fixed"]
            n_grid_checks += 1

    return {"n_grid_checks": n_grid_checks, "total_fixed_in_zone": total_fixed_in_zone}


def check_part3_padberg_invariance_and_rlt1_closure() -> dict[str, float]:
    """Theorem 2(3) [Sec. 3.4; Supp. S2.2, Eq. (S4)]:
      - On homogeneous K_n with integer A in 1..n-1, the fractional witness x_i = y_{ij} = A/n
        satisfies all McCormick and Padberg triangle inequalities, yielding G_tri = G_Lag > 0.
      - Appending first-level RLT-1 cuts sum_{j != i} y_{ij} <= (A - 1) x_i [Eq. (S4)]
        closes the gap identically: G_RLT1 = 0.
    """
    max_tri_diff = 0.0
    max_rlt1_gap = 0.0
    n_lp_cases = 0

    # Full sweep on K_8 (all A = 1..7) and representative budgets on K_12 (A in {2, 4, 6, 8, 10}).
    test_specs = [(8, A, 1.5, 2.0) for A in range(1, 8)] + [
        (12, A, 1.0, 2.0) for A in (2, 4, 6, 8, 10)
    ]
    for n, A, r_bar, q_bar in test_specs:
        r = np.full(n, r_bar, dtype=np.float64)
        Q = np.triu(np.full((n, n), q_bar, dtype=np.float64), k=1)
        w = np.ones(n, dtype=np.float64)

        F_star = A * r_bar + 0.5 * A * (A - 1) * q_bar
        G_lag = 0.5 * A * (n - A) * q_bar
        U_dual = F_star + G_lag

        # Verify analytic fractional witness x_i = y_{ij} = A / n satisfies all triangle cuts.
        x_w = A / float(n)
        y_w = A / float(n)
        assert 0.0 <= y_w <= x_w and 2.0 * x_w - 1.0 <= y_w + 1e-12
        assert (3.0 * x_w - 3.0 * y_w) <= 1.0 + 1e-12
        assert abs((y_w + y_w - y_w - x_w) - 0.0) < 1e-12
        witness_obj = n * r_bar * x_w + (n * (n - 1) / 2.0) * q_bar * y_w
        assert abs(witness_obj - U_dual) < 1e-12

        lp_mcc = _solve_bqp_polyhedral_lp(r, Q, w, float(A), add_triangles=False, add_rlt1=False)
        lp_tri = _solve_bqp_polyhedral_lp(r, Q, w, float(A), add_triangles=True, add_rlt1=False)
        lp_rlt1 = _solve_bqp_polyhedral_lp(r, Q, w, float(A), add_triangles=False, add_rlt1=True)

        G_mcc = lp_mcc["upper_bound"] - F_star
        G_tri = lp_tri["upper_bound"] - F_star
        G_rlt1 = lp_rlt1["upper_bound"] - F_star

        assert abs(G_mcc - G_lag) < 1e-9, f"K_{n} A={A}: G_mcc={G_mcc} != G_lag={G_lag}"
        assert abs(G_tri - G_lag) < 1e-9, f"K_{n} A={A}: G_tri={G_tri} != G_lag={G_lag}"
        assert abs(G_rlt1) < 1e-9, f"K_{n} A={A}: G_rlt1={G_rlt1} != 0"

        max_tri_diff = max(max_tri_diff, abs(G_tri - G_lag))
        max_rlt1_gap = max(max_rlt1_gap, abs(G_rlt1))
        n_lp_cases += 1

    # Heterogeneous pure-halo control: RLT-1 remains a valid upper bound and strictly tightens gap.
    rng = np.random.default_rng(77)
    r_h = rng.uniform(0.5, 3.0, size=8)
    Q_h = np.triu(rng.uniform(0.5, 3.0, size=(8, 8)), k=1)
    w_h = np.ones(8, dtype=np.float64)
    bqp_h = ConstrainedBQP(r=r_h, Q_upper=Q_h, constraints=[LinearConstraint("slots", w_h, 4.0, "le")])
    bf_h = exact_bruteforce_bqp(bqp_h)
    u_tri_h = _solve_bqp_polyhedral_lp(r_h, Q_h, w_h, 4.0, add_triangles=True, add_rlt1=False)["upper_bound"]
    u_rlt_h = _solve_bqp_polyhedral_lp(r_h, Q_h, w_h, 4.0, add_triangles=False, add_rlt1=True)["upper_bound"]
    assert u_rlt_h >= bf_h["F_star"] - 1e-9
    assert u_rlt_h < u_tri_h - 1e-3

    # Verify zero-error RLT-1 persistence on the heterogeneous instance (sanity tie-in with Sec. 3.4).
    A_h, b_h = bqp_h.standard_le_matrix()
    chk_h = check_fixings_against_optima(
        guarded_lagrangian_probe(bqp_h.c_min, bqp_h.W_min_upper, 0.0, A_h, b_h, incumbent_x=bf_h["x_star"])["fixed"],
        bf_h["opt_states"],
    )
    assert chk_h["n_errors_strong"] == 0

    return {
        "n_lp_cases": float(n_lp_cases),
        "max_tri_diff": max_tri_diff,
        "max_rlt1_gap": max_rlt1_gap,
        "het_tri_gap": u_tri_h - bf_h["F_star"],
        "het_rlt1_gap": u_rlt_h - bf_h["F_star"],
    }


def main() -> None:
    p1 = check_part1_unconstrained_and_lagrangian_gap()
    p2 = check_part2_no_go_zone()
    p3 = check_part3_padberg_invariance_and_rlt1_closure()

    print("Theorem 2 Verification (Sec. 3.4, Online Supplement S2.2, Eqs. (S1)-(S4))")
    print("-" * 82)
    print(
        f"[PASS] Part 1 (Gap Law)  : {int(p1['n_kn_cases'])} K_n cases (max err={p1['max_kn_err']:.2e}, "
        f"K_12 A=6 G_Lag={p1['k12_a6_gap']:.1f}); het. Eq. (S2) min slack={p1['min_slack_s2']:+.2e}"
    )
    print(
        f"[PASS] Part 2 (No-Go)    : {p2['n_grid_checks']} multiplier checks across [lam_low, lam_high], "
        f"total fixings={p2['total_fixed_in_zone']} (strictly 0/n)"
    )
    print(
        f"[PASS] Part 3 (Tri/RLT1) : {int(p3['n_lp_cases'])} K_n LPs max|G_tri-G_Lag|={p3['max_tri_diff']:.2e}, "
        f"max|G_RLT1|={p3['max_rlt1_gap']:.2e}; het. gap {p3['het_tri_gap']:.4f} -> {p3['het_rlt1_gap']:.4f}"
    )


if __name__ == "__main__":
    main()
