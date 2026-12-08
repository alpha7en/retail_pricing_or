"""Exact roof-duality max-flow, guarded Lagrangian QPBO-P persistence, pure-halo
no-go diagnostics, and sparse intra-SKU Temporal RLT-1 probing (Sec. 3.4, Sec. 5.2-5.3,
Appendix A-B; Thm. 1, Remark 2, Thm. 2, Lem. 1, Prop. 1-3, Alg. 1; Online Supplement S2).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import highspy
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.csgraph import maximum_flow

from .domain_wall import add_dw_chain_penalty, dw_chain_penalty_threshold, dw_decode_tiers


def restrict_qubo(
    c: np.ndarray,
    W_upper: np.ndarray,
    const: float,
    fixed: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Restrict minimization QUBO (c, W_upper, const) to free variables under x_S = fixed."""
    c_arr = np.asarray(c, dtype=np.float64)
    W = np.triu(np.asarray(W_upper, dtype=np.float64), k=1)
    n = len(c_arr)
    free = np.array([i for i in range(n) if i not in fixed], dtype=np.int64)
    xf = np.zeros(n, dtype=np.float64)
    for idx, val in fixed.items():
        xf[int(idx)] = float(val)
    new_const = float(const + np.dot(c_arr, xf) + float(xf @ W @ xf))
    new_c = c_arr[free] + (W + W.T)[free, :] @ xf
    new_W = W[np.ix_(free, free)].copy()
    return new_c, new_W, new_const, free


def roof_duality_flow(
    c: np.ndarray,
    W_upper: np.ndarray,
    const: float = 0.0,
    scale_digits: int = 9,
    floor_capacities: bool = True,
    fixed_scale: int | None = None,
) -> dict[str, Any]:
    """Solve symmetrized roof-duality max-flow on E(x) = const + c^T x + sum_{i<j} W_{ij} x_i x_j
    (Hammer et al. 1984; Boros & Hammer 2002; Kolmogorov & Rother 2007).

    With floor_capacities=True (Lemma 1, Eq. (3) / Appendix Eq. (B.1)), every arc capacity
    c_{uv} >= 0 is replaced by floor(S_cap * c_{uv}), guaranteeing
        lower_bound <= L_QPBO <= min_{x in {0,1}^n} E(x).
    Residual-graph labels (`residual_fixed`) are returned for diagnostics and bundle subgradients;
    per Remark 2 (Online Supplement Counterexample 1E), floored residual labels are never
    copied directly as certified fixings without opposite-branch probing.
    """
    c_arr = np.asarray(c, dtype=np.float64).copy()
    W = np.triu(np.asarray(W_upper, dtype=np.float64), k=1)
    n = len(c_arr)
    if n == 0:
        return {
            "lower_bound": float(const),
            "residual_fixed": {},
            "half_integral": np.zeros(0, dtype=np.float64),
            "scale_cap": 0,
            "flow_value": 0,
            "offset_neg": 0.0,
            "fp_margin": 1e-11 * (1.0 + abs(float(const))),
        }

    # Fold submodular couplings W_{ij} < 0 into symmetrized linear terms c_tilde.
    c_tilde = c_arr.copy()
    neg_rows, neg_cols = np.nonzero(W < -1e-15)
    for i, j in zip(neg_rows, neg_cols):
        half_w = 0.5 * float(W[i, j])
        c_tilde[i] += half_w
        c_tilde[j] += half_w
    pos_rows, pos_cols = np.nonzero(W > 1e-15)

    mag = abs(float(const)) + float(np.sum(np.abs(c_arr))) + float(np.sum(np.abs(W)))
    fp_margin = 1e-11 * (1.0 + mag)

    total_mag = float(
        2.0 * np.sum(np.abs(c_tilde))
        + 2.0 * np.sum(np.abs(W[pos_rows, pos_cols]))
        + 2.0 * np.sum(np.abs(W[neg_rows, neg_cols]))
    )
    if total_mag <= 1e-15:
        return {
            "lower_bound": float(const),
            "residual_fixed": {},
            "half_integral": np.full(n, 0.5, dtype=np.float64),
            "scale_cap": 0,
            "flow_value": 0,
            "offset_neg": 0.0,
            "fp_margin": fp_margin,
        }

    if fixed_scale is not None:
        if fixed_scale <= 0 or fixed_scale % 2 != 0:
            raise ValueError("fixed_scale must be a positive even integer (Lemma 1).")
        S_cap = int(fixed_scale)
    else:
        # Int32-safe even scaling S_cap keeping total network capacity <= 2e8 << 2^31 - 1.
        S_raw = min(10 ** min(scale_digits, 6), max(100, int(2e8 / max(1.0, total_mag))))
        S_cap = max(2, int((S_raw // 2) * 2))

    s_node, t_node, n_nodes = 0, 2 * n + 1, 2 * n + 2
    rows: list[int] = []
    cols: list[int] = []
    caps: list[int] = []

    def add_arc(u: int, v: int, cap: float) -> None:
        cap_int = int(math.floor(cap * S_cap)) if floor_capacities else int(round(cap * S_cap))
        if cap_int > 0:
            rows.append(u)
            cols.append(v)
            caps.append(cap_int)

    offset_neg = 0.0
    for i in range(n):
        vi, vbi = 1 + i, 1 + n + i
        if c_tilde[i] > 1e-15:
            add_arc(vi, t_node, float(c_tilde[i]))
            add_arc(s_node, vbi, float(c_tilde[i]))
        elif c_tilde[i] < -1e-15:
            u_val = float(-c_tilde[i])
            add_arc(s_node, vi, u_val)
            add_arc(vbi, t_node, u_val)
            offset_neg += float(c_tilde[i])

    for i, j in zip(pos_rows, pos_cols):
        w = float(W[i, j])
        vi, vj = 1 + int(i), 1 + int(j)
        vbi, vbj = 1 + n + int(i), 1 + n + int(j)
        add_arc(vi, vbj, w)
        add_arc(vj, vbi, w)

    for i, j in zip(neg_rows, neg_cols):
        half_w = 0.5 * float(-W[i, j])
        vi, vj = 1 + int(i), 1 + int(j)
        vbi, vbj = 1 + n + int(i), 1 + n + int(j)
        add_arc(vi, vj, half_w)
        add_arc(vj, vi, half_w)
        add_arc(vbi, vbj, half_w)
        add_arc(vbj, vbi, half_w)

    C_mat = sparse.csr_matrix(
        (np.asarray(caps, dtype=np.int32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_nodes, n_nodes),
        dtype=np.int32,
    )
    C_mat.sum_duplicates()

    mf = maximum_flow(C_mat, s_node, t_node)
    flow_int = int(mf.flow_value)
    # Eq. (3) / Lemma 1: const + offset_neg + Phi_hat / (2 * S_cap).
    lower_bound = float(const + offset_neg + flow_int / (2.0 * S_cap))

    # Symmetrized residual graph reachability from s and reverse reachability to t.
    R_mat = (C_mat - mf.flow).tocoo()
    mask = R_mat.data > 0
    r_u, r_v = R_mat.row[mask], R_mat.col[mask]
    dual = np.empty(n_nodes, dtype=np.int32)
    dual[s_node], dual[t_node] = t_node, s_node
    for i in range(n):
        dual[1 + i] = 1 + n + i
        dual[1 + n + i] = 1 + i

    all_u = np.concatenate([r_u, dual[r_v]])
    all_v = np.concatenate([r_v, dual[r_u]])
    adj = sparse.csr_matrix((np.ones(len(all_u), dtype=np.int8), (all_u, all_v)), shape=(n_nodes, n_nodes))
    reach_s = _bfs_reachable(adj, s_node)
    reach_t = _bfs_reachable(adj.T.tocsr(), t_node)

    residual_fixed: dict[int, int] = {}
    half_int = np.full(n, 0.5, dtype=np.float64)
    for i in range(n):
        vi, vbi = 1 + i, 1 + n + i
        if reach_s[vi] and reach_t[vbi] and not reach_s[vbi] and not reach_t[vi]:
            residual_fixed[i] = 1
            half_int[i] = 1.0
        elif reach_s[vbi] and reach_t[vi] and not reach_s[vi] and not reach_t[vbi]:
            residual_fixed[i] = 0
            half_int[i] = 0.0

    return {
        "lower_bound": lower_bound,
        "residual_fixed": residual_fixed,
        "half_integral": half_int,
        "scale_cap": S_cap,
        "flow_value": flow_int,
        "offset_neg": offset_neg,
        "fp_margin": fp_margin,
    }


def _bfs_reachable(adj: sparse.csr_matrix, start: int) -> np.ndarray:
    reach = np.zeros(adj.shape[0], dtype=bool)
    reach[start] = True
    queue = [start]
    indptr, indices = adj.indptr, adj.indices
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for k in range(indptr[u], indptr[u + 1]):
            nb = int(indices[k])
            if not reach[nb]:
                reach[nb] = True
                queue.append(nb)
    return reach


def check_fixings_against_optima(
    fixed: dict[int, int], opt_states: np.ndarray
) -> dict[str, Any]:
    """Verify strong persistence (agreement with every global optimum in F*) and survival."""
    if not fixed:
        return {
            "n_fixed": 0,
            "n_errors_strong": 0,
            "p_err_strong": 0.0,
            "any_opt_survives": True,
        }
    n_err = sum(1 for idx, val in fixed.items() if not np.all(opt_states[:, int(idx)] == int(val)))
    surv = np.ones(len(opt_states), dtype=bool)
    for idx, val in fixed.items():
        surv &= opt_states[:, int(idx)] == int(val)
    return {
        "n_fixed": len(fixed),
        "n_errors_strong": int(n_err),
        "p_err_strong": float(n_err) / float(len(fixed)),
        "any_opt_survives": bool(np.any(surv)),
    }


def pure_halo_no_go_bounds(
    F_star: float, F_all: float, w_all: float, budget: float
) -> dict[str, float]:
    """Duality-gap lower bound and single-multiplier no-go interval [Theorem 2; Supp. S2.2]."""
    gap_lb = (budget / w_all) * F_all - F_star
    lam_low = F_star / budget
    lam_cross = F_all / w_all
    lam_high = (F_all - F_star) / (w_all - budget)
    return {
        "gap_lower_bound": float(gap_lb),
        "lam_low": float(lam_low),
        "lam_cross": float(lam_cross),
        "lam_high": float(lam_high),
    }


def propagate_linear_bounds(
    n_vars: int,
    A_le: np.ndarray,
    b_le: np.ndarray,
    fixed: dict[int, int],
    dw_K: int | None = None,
    tol: float = 1e-9,
) -> bool:
    """Exact domain propagation for DW chain monotonicity and linear constraints A_le u <= b_le."""
    changed_any = False
    d_w = (dw_K - 1) if dw_K is not None else 0
    n_slots = n_vars // d_w if d_w > 0 else 0

    while True:
        changed = False
        if d_w >= 2:
            for s in range(n_slots):
                base = s * d_w
                for r in range(d_w):
                    v = fixed.get(base + r)
                    if v == 1:
                        for prev in range(r):
                            if (base + prev) not in fixed:
                                fixed[base + prev] = 1
                                changed = True
                    elif v == 0:
                        for nxt in range(r + 1, d_w):
                            if (base + nxt) not in fixed:
                                fixed[base + nxt] = 0
                                changed = True

        for row_i in range(A_le.shape[0]):
            a = A_le[row_i]
            nz = np.nonzero(np.abs(a) > 1e-15)[0]
            free_row = [int(p) for p in nz if int(p) not in fixed]
            if not free_row:
                continue
            rhs = float(b_le[row_i])
            fixed_sum = sum(float(a[p]) * fixed[int(p)] for p in nz if int(p) in fixed)
            min_free = sum(min(0.0, float(a[p])) for p in free_row)
            base_min = fixed_sum + min_free
            for p in free_row:
                ap = float(a[p])
                if ap > 1e-15 and base_min + ap > rhs + tol:
                    fixed[p] = 0
                    changed = True
                elif ap < -1e-15 and base_min - ap > rhs + tol:
                    fixed[p] = 1
                    changed = True

        if not changed:
            break
        changed_any = True
    return changed_any


def optimize_lagrangian_dual_bundle(
    c_obj: np.ndarray,
    W_obj: np.ndarray,
    const_obj: float,
    A_le: np.ndarray,
    b_le: np.ndarray,
    E_ub: float,
    fixed: dict[int, int] | None = None,
    dw_K: int | None = None,
    max_iters: int = 28,
    lam_init: np.ndarray | None = None,
) -> dict[str, Any]:
    """Trust-region cutting-plane bundle method for max_{lam >= 0} L_QPBO(lam, C_dw)
    (Prop. 1, Alg. 1; Online Supplement S2.3 and Alg. S1).
    """
    fixed_map = {} if fixed is None else fixed
    n_vars = len(c_obj)
    m_rows = A_le.shape[0]
    d_w = (dw_K - 1) if dw_K is not None else 0
    n_slots = n_vars // d_w if d_w > 0 else 0

    def _dw_half_violation(x_half: np.ndarray, free_idx: np.ndarray) -> float:
        if d_w < 2:
            return 0.0
        full = np.zeros(n_vars, dtype=np.float64)
        for p, v in fixed_map.items():
            full[p] = float(v)
        for loc, orig in enumerate(free_idx):
            full[int(orig)] = float(x_half[loc])
        U = full.reshape(n_slots, d_w)
        return float(np.max(np.maximum(0.0, U[:, 1:] - U[:, :-1])))

    def _eval_oracle(lam_vec: np.ndarray, C_val: float) -> tuple[float, np.ndarray, float, np.ndarray]:
        c_f, W_f = (
            add_dw_chain_penalty(c_obj, W_obj, n_slots, dw_K, C_val)
            if dw_K is not None and C_val > 0.0
            else (c_obj.copy(), W_obj.copy())
        )
        c_lam = c_f + (A_le.T @ lam_vec if m_rows > 0 else 0.0)
        const_lam = const_obj - (float(np.dot(lam_vec, b_le)) if m_rows > 0 else 0.0)
        c_sub, W_sub, k_sub, free = restrict_qubo(c_lam, W_f, const_lam, fixed_map)
        res = roof_duality_flow(c_sub, W_sub, k_sub, floor_capacities=True)
        u_half = np.zeros(n_vars, dtype=np.float64)
        for p, v in fixed_map.items():
            u_half[p] = float(v)
        for loc, orig in enumerate(free):
            u_half[int(orig)] = float(res["half_integral"][loc])
        subgrad = (A_le @ u_half - b_le) if m_rows > 0 else np.zeros(0, dtype=np.float64)
        return float(res["lower_bound"]), subgrad, _dw_half_violation(res["half_integral"], free), res["half_integral"]

    lam_ctr = np.zeros(m_rows, dtype=np.float64) if lam_init is None else np.maximum(0.0, lam_init.copy())
    C_epoch = dw_chain_penalty_threshold(c_obj, W_obj, A_le, lam_ctr, dw_K, safety=1.05) if dw_K is not None else 0.0

    val_ctr, g_ctr, v_dw, xh_ctr = _eval_oracle(lam_ctr, C_epoch)
    if m_rows == 0:
        return {"lam": lam_ctr, "dual_lb": val_ctr, "C_dw": C_epoch, "half_integral": xh_ctr, "iters": 1}
    if v_dw > 1e-6 and dw_K is not None:
        C_epoch = max(2.0 * C_epoch, dw_chain_penalty_threshold(c_obj, W_obj, A_le, lam_ctr, dw_K, safety=1.35))
        val_ctr, g_ctr, _, xh_ctr = _eval_oracle(lam_ctr, C_epoch)

    cuts: list[tuple[np.ndarray, float, np.ndarray]] = [(lam_ctr.copy(), val_ctr, g_ctr.copy())]
    radius = max(2.0, 0.25 * (abs(E_ub) + 1.0) / max(1.0, float(np.linalg.norm(b_le) + 1.0)))
    iters_used = 1

    for it in range(max_iters):
        iters_used = it + 1
        c_lp = np.zeros(m_rows + 1, dtype=np.float64)
        c_lp[-1] = -1.0
        A_ub = np.zeros((len(cuts), m_rows + 1), dtype=np.float64)
        b_ub = np.zeros(len(cuts), dtype=np.float64)
        for j, (lj, vj, gj) in enumerate(cuts):
            A_ub[j, :m_rows] = -gj
            A_ub[j, -1] = 1.0
            b_ub[j] = vj - float(np.dot(gj, lj))

        lb = np.append(np.maximum(0.0, lam_ctr - radius), -1e12)
        ub = np.append(np.minimum(1e4, lam_ctr + radius), 1e12)
        lp = linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lb, ub)), method="highs")
        if lp.status != 0 or lp.x is None:
            break

        lam_cand = np.maximum(0.0, lp.x[:m_rows])
        pred_gain = float(lp.x[-1]) - val_ctr
        if pred_gain < 1e-6:
            break

        val_cand, g_cand, v_dw, xh_cand = _eval_oracle(lam_cand, C_epoch)
        # Lifting C_dw monotonically tightens L_QPBO; reset bundle cuts at the new penalty epoch [Prop. 1].
        if v_dw > 1e-6 and dw_K is not None:
            C_epoch = max(2.0 * C_epoch, dw_chain_penalty_threshold(c_obj, W_obj, A_le, lam_cand, dw_K, safety=1.35))
            val_ctr, g_ctr, _, xh_ctr = _eval_oracle(lam_ctr, C_epoch)
            val_cand, g_cand, _, xh_cand = _eval_oracle(lam_cand, C_epoch)
            cuts = [(lam_ctr.copy(), val_ctr, g_ctr.copy())]

        cuts.append((lam_cand.copy(), val_cand, g_cand.copy()))
        if (val_cand - val_ctr) >= 0.15 * pred_gain:
            lam_ctr, val_ctr, xh_ctr = lam_cand.copy(), val_cand, xh_cand
            radius = min(1e3, radius * 1.5)
        else:
            radius *= 0.5
            if radius < 1e-5:
                break

    return {"lam": lam_ctr, "dual_lb": float(val_ctr), "C_dw": float(C_epoch), "half_integral": xh_ctr, "iters": iters_used}


def guarded_lagrangian_probe(
    c_obj: np.ndarray,
    W_obj: np.ndarray,
    const_obj: float,
    A_le: np.ndarray,
    b_le: np.ndarray,
    incumbent_x: Sequence[int] | np.ndarray,
    lam: Sequence[float] | np.ndarray | None = None,
    dw_K: int | None = None,
    C_dw: float | None = None,
    nbb_pairs: Sequence[tuple[int, int]] | None = None,
    max_rounds: int = 3,
    bundle_iters: int = 28,
    tol_rel: float = 1e-6,
    tol_abs: float = 1e-9,
    fixed_scale: int | None = None,
) -> dict[str, Any]:
    """Guarded Lagrangian QPBO-P variable fixing with zero persistence error (Theorem 1,
    Remark 2, Lemma 1, Algorithm 1).

    Enforces all four Theorem 1 guards strictly:
      (i)   incumbent_x is binary, DW-valid (if dw_K is set), and feasible (A_le x <= b_le);
      (ii)  dual multipliers satisfy lam >= 0;
      (iii) batch updates maintain F* subset F(sigma) via exact propagation and simultaneous fixing;
      (iv)  every fixing requires strict floor-capacity inequality LB_floor > E_UB + eps_tol
            via opposite-branch probing (never copying raw floored residual labels).
    """
    c_arr = np.asarray(c_obj, dtype=np.float64)
    W_arr = np.triu(np.asarray(W_obj, dtype=np.float64), k=1)
    A_arr = np.asarray(A_le, dtype=np.float64).reshape(-1, len(c_arr))
    b_arr = np.asarray(b_le, dtype=np.float64).reshape(-1)
    x_inc = np.asarray(incumbent_x, dtype=np.int64).ravel()

    # Guard (i): strict incumbent feasibility.
    if x_inc.size != len(c_arr) or np.any((x_inc != 0) & (x_inc != 1)):
        raise ValueError("Guard (i) violated: incumbent_x must be a binary vector of length n.")
    if dw_K is not None and dw_decode_tiers(x_inc, dw_K) is None:
        raise ValueError("Guard (i) violated: incumbent_x breaks Domain-Wall chain monotonicity.")
    if A_arr.shape[0] > 0 and np.any(A_arr @ x_inc.astype(np.float64) > b_arr + 1e-9):
        raise ValueError("Guard (i) violated: incumbent_x is infeasible for A_le x <= b_le.")

    # Guard (ii): non-negative Lagrangian multipliers.
    user_lam: np.ndarray | None = None
    if lam is not None:
        user_lam = np.asarray(lam, dtype=np.float64).ravel()
        if user_lam.size != A_arr.shape[0]:
            raise ValueError(f"lam length {user_lam.size} does not match constraint count {A_arr.shape[0]}.")
        if np.any(user_lam < 0.0):
            raise ValueError("Guard (ii) violated: all inequality multipliers lam must satisfy lam >= 0.")

    xf = x_inc.astype(np.float64)
    E_ub = float(const_obj + np.dot(c_arr, xf) + float(xf @ W_arr @ xf))
    n_vars = len(c_arr)
    d_w = (dw_K - 1) if dw_K is not None else 0
    n_slots = n_vars // d_w if d_w > 0 else 0

    nbb_adj: dict[int, list[int]] = {}
    if nbb_pairs is not None:
        for s1, s2 in nbb_pairs:
            nbb_adj.setdefault(int(s1), []).append(int(s2))
            nbb_adj.setdefault(int(s2), []).append(int(s1))

    fixed: dict[int, int] = {}
    last_lam = np.zeros(A_arr.shape[0], dtype=np.float64) if user_lam is None else user_lam.copy()
    last_cdw = 0.0 if C_dw is None else float(C_dw)
    best_dual_lb = -float("inf")

    for rnd in range(max_rounds):
        propagate_linear_bounds(n_vars, A_arr, b_arr, fixed, dw_K=dw_K)
        if len(fixed) == n_vars:
            break

        if user_lam is not None:
            lam_use = user_lam
            C_use = (
                float(C_dw)
                if C_dw is not None
                else (dw_chain_penalty_threshold(c_arr, W_arr, A_arr, lam_use, dw_K) if dw_K is not None else 0.0)
            )
        else:
            bundle = optimize_lagrangian_dual_bundle(
                c_arr,
                W_arr,
                const_obj,
                A_arr,
                b_arr,
                E_ub,
                fixed=fixed,
                dw_K=dw_K,
                max_iters=bundle_iters if rnd == 0 else max(10, bundle_iters // 2),
                lam_init=last_lam if rnd > 0 else None,
            )
            lam_use = bundle["lam"]
            C_use = bundle["C_dw"] if C_dw is None else max(float(C_dw), bundle["C_dw"])
            best_dual_lb = max(best_dual_lb, float(bundle["dual_lb"]))

        last_lam, last_cdw = lam_use.copy(), C_use
        c_pen, W_pen = (
            add_dw_chain_penalty(c_arr, W_arr, n_slots, dw_K, C_use)
            if dw_K is not None and C_use > 0.0
            else (c_arr.copy(), W_arr.copy())
        )
        c_lam = c_pen + (A_arr.T @ lam_use if A_arr.shape[0] > 0 else 0.0)
        const_lam = const_obj - (float(np.dot(lam_use, b_arr)) if A_arr.shape[0] > 0 else 0.0)

        c_sub, W_sub, const_sub, free = restrict_qubo(c_lam, W_pen, const_lam, fixed)
        if len(free) == 0:
            break
        root_flow = roof_duality_flow(c_sub, W_sub, const_sub, floor_capacities=True, fixed_scale=fixed_scale)
        best_dual_lb = max(best_dual_lb, float(root_flow["lower_bound"]))

        eps_tol = max(tol_abs, root_flow["fp_margin"], tol_rel * (1.0 + abs(E_ub)))
        orig_to_loc = {int(o): idx for idx, o in enumerate(free)}
        newly_fixed: dict[int, int] = {}

        for loc_i, orig_i_raw in enumerate(free):
            orig_i = int(orig_i_raw)
            branch0: dict[int, int] = {loc_i: 0}
            branch1: dict[int, int] = {loc_i: 1}
            if d_w >= 2:
                slot_s, step_r = divmod(orig_i, d_w)
                for rr in range(step_r + 1, d_w):
                    nb = slot_s * d_w + rr
                    if nb in orig_to_loc:
                        branch0[orig_to_loc[nb]] = 0
                for rr in range(0, step_r):
                    nb = slot_s * d_w + rr
                    if nb in orig_to_loc:
                        branch1[orig_to_loc[nb]] = 1
                for s_adj in nbb_adj.get(slot_s, ()):
                    for rr in range(d_w):
                        nb = s_adj * d_w + rr
                        if nb in orig_to_loc:
                            branch1[orig_to_loc[nb]] = 0

            c0, W0, k0, _ = restrict_qubo(c_sub, W_sub, const_sub, branch0)
            res0 = roof_duality_flow(c0, W0, k0, floor_capacities=True, fixed_scale=fixed_scale)
            c1, W1, k1, _ = restrict_qubo(c_sub, W_sub, const_sub, branch1)
            res1 = roof_duality_flow(c1, W1, k1, floor_capacities=True, fixed_scale=fixed_scale)

            # Guard (iv): strict inequality Eq. (4) with floor-capacity lower bounds.
            prune0 = res0["lower_bound"] > E_ub + max(eps_tol, res0["fp_margin"])
            prune1 = res1["lower_bound"] > E_ub + max(eps_tol, res1["fp_margin"])
            if prune0 and not prune1:
                newly_fixed[orig_i] = 1
            elif prune1 and not prune0:
                newly_fixed[orig_i] = 0

        if not newly_fixed:
            break
        # Guard (iii): simultaneous batch update preserves F* subset F(sigma).
        fixed.update(newly_fixed)

    propagate_linear_bounds(n_vars, A_arr, b_arr, fixed, dw_K=dw_K)
    return {
        "fixed": fixed,
        "n_fixed": len(fixed),
        "fix_ratio": float(len(fixed)) / float(max(1, n_vars)),
        "E_ub": E_ub,
        "dual_lb": float(best_dual_lb),
        "lam": last_lam,
        "C_dw": last_cdw,
    }


def build_temporal_rlt1_lp(
    c_obj: np.ndarray,
    W_obj: np.ndarray,
    const_obj: float,
    A_le: np.ndarray,
    b_le: np.ndarray,
    M: int,
    K: int,
    monthly_blocks: Sequence[tuple[int, Sequence[int], float]],
    use_rlt1: bool = True,
    use_triangles: bool = True,
) -> dict[str, Any]:
    """Build sparse intra-SKU Temporal RLT-1 LP in DW coordinates (Sec. 5.3, Eq. (7), Prop. 3).

    Lifts only objective pairs E_obj union intra-SKU same-level monthly-block pairs E_temp,
    giving O(M T L_B K) temporal pairs instead of Theta(M^2 T^2 K^2) for dense RLT-1.
    Each monthly_blocks entry is (sku_idx, week_indices, F_max).
    """
    c_arr = np.asarray(c_obj, dtype=np.float64)
    W = np.triu(np.asarray(W_obj, dtype=np.float64), k=1)
    n = len(c_arr)
    d_w = K - 1

    nz_p, nz_q = np.nonzero(np.abs(W) > 1e-12)
    pair_set = {(int(p), int(q)) for p, q in zip(nz_p, nz_q)}
    if use_rlt1 or use_triangles:
        for sku_i, t_list, _ in monthly_blocks:
            weeks = sorted(int(t) for t in t_list)
            for r in range(d_w):
                for a_idx in range(len(weeks)):
                    for b_idx in range(a_idx + 1, len(weeks)):
                        p = (weeks[a_idx] * M + sku_i) * d_w + r
                        q = (weeks[b_idx] * M + sku_i) * d_w + r
                        pair_set.add((min(p, q), max(p, q)))

    pairs = sorted(pair_set)
    p2i = {pq: n + idx for idx, pq in enumerate(pairs)}
    n_tot = n + len(pairs)

    obj = np.zeros(n_tot, dtype=np.float64)
    obj[:n] = c_arr
    for (p, q), yi in p2i.items():
        obj[yi] = float(W[p, q])

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rub: list[float] = []
    rid = 0

    def add_le(ci: Sequence[int], cv: Sequence[float], rhs: float) -> None:
        nonlocal rid
        for cj, vv in zip(ci, cv):
            if abs(vv) > 1e-15:
                rows.append(rid)
                cols.append(int(cj))
                vals.append(float(vv))
        rub.append(float(rhs))
        rid += 1

    for (p, q), yi in p2i.items():
        add_le([yi, p], [1.0, -1.0], 0.0)
        add_le([yi, q], [1.0, -1.0], 0.0)
        add_le([p, q, yi], [1.0, 1.0, -1.0], 1.0)

    for row_i in range(A_le.shape[0]):
        nz = np.nonzero(np.abs(A_le[row_i]) > 1e-15)[0]
        if nz.size > 0:
            add_le(nz.tolist(), A_le[row_i, nz].tolist(), float(b_le[row_i]))

    n_rlt1 = 0
    if use_rlt1:
        # Eq. (7): (1 - F_max) u_t + sum_{s != t} y_{ts} <= 0 and F_max u_t + sum (u_s - y_{ts}) <= F_max.
        for sku_i, t_list, f_max in monthly_blocks:
            weeks = sorted(int(t) for t in t_list)
            for r in range(d_w):
                vars_r = [(t * M + sku_i) * d_w + r for t in weeks]
                for p in vars_r:
                    ci = [p] + [p2i[(min(p, q), max(p, q))] for q in vars_r if q != p]
                    cv = [1.0 - f_max] + [1.0] * (len(vars_r) - 1)
                    add_le(ci, cv, 0.0)

                    ci2 = [p]
                    cv2 = [f_max]
                    for q in vars_r:
                        if q != p:
                            ci2.extend([q, p2i[(min(p, q), max(p, q))]])
                            cv2.extend([1.0, -1.0])
                    add_le(ci2, cv2, f_max)
                    n_rlt1 += 2

    n_tri = 0
    if use_triangles:
        for sku_i, t_list, _ in monthly_blocks:
            weeks = sorted(int(t) for t in t_list)
            if len(weeks) < 3:
                continue
            for r in range(d_w):
                vars_r = [(t * M + sku_i) * d_w + r for t in weeks]
                for a in range(len(vars_r)):
                    for b in range(a + 1, len(vars_r)):
                        for c_k in range(b + 1, len(vars_r)):
                            p, q, s_v = vars_r[a], vars_r[b], vars_r[c_k]
                            ypq, yps, yqs = p2i[(p, q)], p2i[(p, s_v)], p2i[(q, s_v)]
                            add_le([p, q, s_v, ypq, yps, yqs], [1.0, 1.0, 1.0, -1.0, -1.0, -1.0], 1.0)
                            add_le([ypq, yps, yqs, p], [1.0, 1.0, -1.0, -1.0], 0.0)
                            add_le([ypq, yqs, yps, q], [1.0, 1.0, -1.0, -1.0], 0.0)
                            add_le([yps, yqs, ypq, s_v], [1.0, 1.0, -1.0, -1.0], 0.0)
                            n_tri += 4

    A_csc = sparse.csc_matrix((vals, (rows, cols)), shape=(rid, n_tot), dtype=np.float64)
    A_csc.sort_indices()
    return {
        "n_dw": n,
        "n_pairs": len(pairs),
        "n_tot": n_tot,
        "n_rows": rid,
        "n_rlt1": n_rlt1,
        "n_tri": n_tri,
        "obj": obj,
        "const_dw": float(const_obj),
        "A_csc": A_csc,
        "rub": np.asarray(rub, dtype=np.float64),
    }


def temporal_rlt1_probe(
    c_obj: np.ndarray,
    W_obj: np.ndarray,
    const_obj: float,
    A_le: np.ndarray,
    b_le: np.ndarray,
    M: int,
    K: int,
    monthly_blocks: Sequence[tuple[int, Sequence[int], float]],
    incumbent_u: Sequence[int] | np.ndarray,
    use_rlt1: bool = True,
    use_triangles: bool = True,
    max_rounds: int = 2,
    tol_rel: float = 1e-6,
) -> dict[str, Any]:
    """Warm-started single-threaded HiGHS strong-branching probe over the sparse
    Temporal RLT-1 LP (Sec. 5.3, Alg. 1).
    """
    u_inc = np.asarray(incumbent_u, dtype=np.int64).ravel()
    if dw_decode_tiers(u_inc, K) is None:
        raise ValueError("incumbent_u violates Domain-Wall monotonicity.")
    if A_le.shape[0] > 0 and np.any(A_le @ u_inc.astype(np.float64) > b_le + 1e-9):
        raise ValueError("incumbent_u is infeasible for A_le u <= b_le.")

    E_ub = float(const_obj + np.dot(c_obj, u_inc) + float(u_inc @ np.triu(W_obj, k=1) @ u_inc))
    model = build_temporal_rlt1_lp(
        c_obj, W_obj, const_obj, A_le, b_le, M, K, monthly_blocks,
        use_rlt1=use_rlt1, use_triangles=use_triangles,
    )
    n, n_tot, d_w = model["n_dw"], model["n_tot"], K - 1
    const_dw = model["const_dw"]

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)

    lp = highspy.HighsLp()
    lp.num_col_ = int(n_tot)
    lp.num_row_ = int(model["n_rows"])
    lp.col_cost_ = model["obj"]
    lp.col_lower_ = np.zeros(n_tot, dtype=np.float64)
    lp.col_upper_ = np.ones(n_tot, dtype=np.float64)
    lp.row_lower_ = np.full(model["n_rows"], -highspy.kHighsInf, dtype=np.float64)
    lp.row_upper_ = model["rub"]
    A_c = model["A_csc"]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A_c.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A_c.indices.astype(np.int32)
    lp.a_matrix_.value_ = A_c.data.astype(np.float64)
    h.passModel(lp)

    def _solve_now() -> tuple[str, float, np.ndarray | None]:
        h.run()
        st = h.getModelStatus()
        if st == highspy.HighsModelStatus.kInfeasible:
            return "infeasible", float("inf"), None
        if st == highspy.HighsModelStatus.kOptimal:
            return "optimal", float(const_dw + h.getInfo().objective_function_value), np.asarray(h.getSolution().col_value[:n])
        return st.name, -float("inf"), None

    fixed: dict[int, int] = {}
    root_lb = float("nan")
    safe_tol = max(1e-9, tol_rel * (1.0 + abs(E_ub)))

    for rnd in range(max_rounds):
        propagate_linear_bounds(n, A_le, b_le, fixed, dw_K=K)
        for p_idx, val in fixed.items():
            h.changeColBounds(int(p_idx), float(val), float(val))
        if len(fixed) == n:
            break
        st_r, lb_r, u_root = _solve_now()
        if st_r != "optimal" or u_root is None:
            break
        if rnd == 0:
            root_lb = lb_r

        newly_fixed: dict[int, int] = {}
        for p in range(n):
            if p in fixed:
                continue
            slot_s, step_r = divmod(p, d_w)
            b0 = {p: 0}
            for rr in range(step_r + 1, d_w):
                nb = slot_s * d_w + rr
                if nb not in fixed:
                    b0[nb] = 0
            b1 = {p: 1}
            for rr in range(0, step_r):
                nb = slot_s * d_w + rr
                if nb not in fixed:
                    b1[nb] = 1

            prune0 = False
            if not all(u_root[v] <= 1e-7 for v in b0):
                for v_i, v_val in b0.items():
                    h.changeColBounds(int(v_i), float(v_val), float(v_val))
                st0, lb0, _ = _solve_now()
                for v_i in b0:
                    h.changeColBounds(int(v_i), 0.0, 1.0)
                prune0 = (st0 == "infeasible") or (st0 == "optimal" and lb0 > E_ub + safe_tol)

            prune1 = False
            if not all(u_root[v] >= 1.0 - 1e-7 for v in b1):
                for v_i, v_val in b1.items():
                    h.changeColBounds(int(v_i), float(v_val), float(v_val))
                st1, lb1, _ = _solve_now()
                for v_i in b1:
                    h.changeColBounds(int(v_i), 0.0, 1.0)
                prune1 = (st1 == "infeasible") or (st1 == "optimal" and lb1 > E_ub + safe_tol)

            if prune0 and not prune1:
                newly_fixed[p] = 1
            elif prune1 and not prune0:
                newly_fixed[p] = 0

        if not newly_fixed:
            break
        fixed.update(newly_fixed)

    propagate_linear_bounds(n, A_le, b_le, fixed, dw_K=K)
    return {
        "fixed": fixed,
        "n_fixed": len(fixed),
        "fix_ratio": float(len(fixed)) / float(max(1, n)),
        "root_lp_lb": root_lb,
        "E_ub": E_ub,
        "n_pairs": model["n_pairs"],
    }
