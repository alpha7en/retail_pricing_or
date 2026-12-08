"""Centered-rank polyhedral crossover diagnostics, single-threaded HiGHS
relaxations (OH-McCormick, Stair-0, Stair-1, Compact Bilinear), Clarabel/CVXPY
Domain-Wall SDP and SDP+TRI, and dual-valid QCR with Eigen-OA spectral
disaggregation (Sec. 4.1-4.3; Online Supplement S2.5, Prop. S1, Eqs. (S14)-(S15);
Online Supplement S3, Eq. (S16)).
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import highspy
import numpy as np
from scipy import sparse

from .domain_wall import dw_transform_matrix
from .instances import MultiTierInstance, deterministic_seed


def centering_matrix(K: int) -> np.ndarray:
    """Return the centering projector H_K = I_K - (1/K) 1_K 1_K^T onto 1_K^perp [Sec. 4.1]."""
    if K < 2:
        raise ValueError("K must be at least 2.")
    return np.eye(K, dtype=np.float64) - np.ones((K, K), dtype=np.float64) / float(K)


def center_kernel(P: np.ndarray) -> np.ndarray:
    """Double-center a (K, K) interaction block: P_tilde = H_K P H_K [Sec. 4.1]."""
    P_arr = np.asarray(P, dtype=np.float64)
    if P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1]:
        raise ValueError(f"Expected square (K, K) kernel matrix, got {P_arr.shape}.")
    H = centering_matrix(P_arr.shape[0])
    return H @ P_arr @ H


def centered_rank(P: np.ndarray, tol: float = 1e-8) -> int:
    """Effective centered rank rank_cent(P) = rank(H_K P H_K) [Sec. 4.1-4.2]."""
    P_tilde = center_kernel(P)
    svals = np.linalg.svd(P_tilde, compute_uv=False)
    if svals.size == 0 or svals[0] <= tol:
        return 0
    return int(np.sum(svals > tol * max(1.0, float(svals[0]))))


def centered_orthonormal_basis(discounts: Sequence[float] | np.ndarray) -> np.ndarray:
    """Build (K, K-1) orthonormal basis U of 1_K^perp with U U^T = H_K ordered from smooth
    linear discount mode u_1 = H_K d / ||H_K d||_2 to oscillatory polynomial modes
    [Online Supplement S2.5].
    """
    d = np.asarray(discounts, dtype=np.float64).ravel()
    K = len(d)
    H = centering_matrix(K)

    d_c = H @ d
    n1 = float(np.linalg.norm(d_c))
    if n1 <= 1e-12:
        raise ValueError("Discount ladder must be non-constant.")
    u1 = d_c / n1
    cols: list[np.ndarray] = [u1]

    if K >= 3:
        d_thr = 0.249 if float(np.max(d)) >= 0.25 else 0.70 * float(np.max(d))
        thr = (d >= d_thr).astype(np.float64)
        t_c = H @ thr
        t_c = t_c - float(np.dot(t_c, u1)) * u1
        if float(np.linalg.norm(t_c)) < 1e-10:
            t_c = H @ (d * d)
            t_c = t_c - float(np.dot(t_c, u1)) * u1
        cols.append(t_c / float(np.linalg.norm(t_c)))

    grid = np.linspace(-1.0, 1.0, K, dtype=np.float64)
    for deg in range(2, K + 4):
        if len(cols) == K - 1:
            break
        v = H @ (grid ** deg)
        for u in cols:
            v = v - float(np.dot(v, u)) * u
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            cols.append(v / nv)

    return np.column_stack(cols)


def rank_r_centered_kernel(U_basis: np.ndarray, rank_r: int) -> np.ndarray:
    """Unit-Frobenius symmetric centered kernel P^(r) = (1 / sqrt(r)) U_{:,1:r} U_{:,1:r}^T
    [Online Supplement S2.5].
    """
    _, max_r = U_basis.shape
    if not (1 <= rank_r <= max_r):
        raise ValueError(f"rank_r must lie in [1, {max_r}], got {rank_r}.")
    U_r = U_basis[:, :rank_r]
    return (U_r @ U_r.T) / math.sqrt(float(rank_r))


def dw_oscillation_index(P: np.ndarray) -> float:
    """DW Laplacian oscillation amplification rho_osc(P) = ||A_K^T P A_K||_F / ||P||_F
    [Sec. 4.2; Online Supplement S2.5, Prop. S1, Eq. (S14)].
    """
    P_arr = np.asarray(P, dtype=np.float64)
    K = P_arr.shape[0]
    _, A_K = dw_transform_matrix(K)
    B_dw = A_K.T @ P_arr @ A_K
    denom = float(np.linalg.norm(P_arr, "fro"))
    return 0.0 if denom <= 1e-15 else float(np.linalg.norm(B_dw, "fro") / denom)


def rho_osc_endpoints(K: int) -> dict[str, float]:
    """Closed-form uniform-grid endpoints for rho_osc(1) and rho_osc(K-1)
    [Online Supplement S2.5, Prop. S1, Eq. (S15)].
    """
    if K < 2:
        raise ValueError("K must be at least 2.")
    rho_1 = 12.0 / float(K * (K + 1))
    rho_full = math.sqrt(float(6 * K - 8) / float(K - 1))
    return {
        "rho_osc_1": rho_1,
        "rho_osc_full": rho_full,
        "amplification_ratio": rho_full / rho_1,
    }


def project_instance_centered_rank(
    base_inst: MultiTierInstance,
    U_basis: np.ndarray,
    rank_r: int,
) -> MultiTierInstance:
    """Project every pairwise block onto centered rank r preserving ||H_K P_ij H_K||_F,
    univariate margins pi, and constraints identically across r = 1..K-1 [Sec. 4.2].
    """
    K = base_inst.K
    H = centering_matrix(K)
    P_unit = rank_r_centered_kernel(U_basis, rank_r)
    pairs_new: dict[tuple[int, int], np.ndarray] = {}
    for (s1, s2), blk in base_inst.pair_kernels.items():
        W_c = H @ blk @ H
        frob = float(np.linalg.norm(W_c, "fro"))
        sgn = 1.0 if float(np.trace(W_c)) >= 0.0 else -1.0
        pairs_new[(s1, s2)] = (frob * sgn) * P_unit
    return MultiTierInstance(
        M=base_inst.M,
        K=K,
        discounts=base_inst.discounts.copy(),
        p_reg=base_inst.p_reg.copy(),
        cost=base_inst.cost.copy(),
        pi=base_inst.pi.copy(),
        pair_kernels=pairs_new,
        constraints=list(base_inst.constraints),
        T=base_inst.T,
        lam_menu=base_inst.lam_menu,
        price_ladders=base_inst.price_ladders,
        no_back_to_back=base_inst.no_back_to_back,
        monthly_blocks=list(base_inst.monthly_blocks),
        Gamma=None,
        is_bilinear=(rank_r == 1),
        kernel=f"centered_rank_{rank_r}",
        const_offset=base_inst.const_offset,
        brands=base_inst.brands,
        meta={**base_inst.meta, "centered_rank": int(rank_r)},
    )


def project_to_compact_bilinear(
    inst: MultiTierInstance,
) -> tuple[MultiTierInstance, dict[str, float]]:
    """Frobenius-optimal rank-1 affine-bilinear projection of arbitrary pairwise kernels
    onto {c_0 + alpha_a + beta_b + Gamma_{ij} d_a d_b} [Sec. 4.1].
    """
    if inst.T != 1:
        raise ValueError("Compact Bilinear projection is defined for single-period (T=1) instances.")
    M, K = inst.M, inst.K
    d = inst.discounts
    d_tilde = d - float(np.mean(d))
    denom = float(np.dot(d_tilde, d_tilde) ** 2)
    if denom <= 1e-18:
        raise ValueError("Degenerate discount ladder.")

    pi_proj = inst.pi.copy()
    const_proj = float(inst.const_offset)
    Gamma_proj = np.zeros((M, M), dtype=np.float64)
    pairs_proj: dict[tuple[int, int], np.ndarray] = {}

    sq_err = 0.0
    sq_norm = 0.0
    sq_cent_norm = 0.0
    ranks: list[int] = []

    for (i, j), W_ij in inst.pair_kernels.items():
        W_cent = center_kernel(W_ij)
        ranks.append(centered_rank(W_ij))

        g_hat = float((d_tilde @ W_cent @ d_tilde) / denom)
        Gamma_proj[i, j] = g_hat
        Gamma_proj[j, i] = g_hat
        bilin = g_hat * np.outer(d, d)
        pairs_proj[(i, j)] = bilin

        rem = W_ij - bilin
        rem_r = np.mean(rem, axis=1)
        rem_c = np.mean(rem, axis=0)
        rem_t = float(np.mean(rem))
        pi_proj[i, :] += rem_r
        pi_proj[j, :] += rem_c
        const_proj -= rem_t

        resid = rem - rem_r[:, None] - rem_c[None, :] + rem_t
        sq_err += float(np.sum(resid * resid))
        sq_norm += float(np.sum(W_ij * W_ij))
        sq_cent_norm += float(np.sum(W_cent * W_cent))

    proj_inst = MultiTierInstance(
        M=M,
        K=K,
        discounts=d.copy(),
        p_reg=inst.p_reg.copy(),
        cost=inst.cost.copy(),
        pi=pi_proj,
        pair_kernels=pairs_proj,
        constraints=list(inst.constraints),
        T=1,
        Gamma=Gamma_proj,
        is_bilinear=True,
        kernel=f"bilinear_proj_{inst.kernel}",
        const_offset=const_proj,
        brands=inst.brands,
        meta={**inst.meta, "is_projected_surrogate": not inst.is_bilinear},
    )
    stats = {
        "rel_frob_err_raw": math.sqrt(sq_err / max(sq_norm, 1e-18)),
        "rel_frob_err_centered": math.sqrt(sq_err / max(sq_cent_norm, 1e-18)),
        "mean_centered_rank": float(np.mean(ranks)) if ranks else 0.0,
        "max_centered_rank": int(max(ranks)) if ranks else 0,
    }
    return proj_inst, stats


def solve_highs_lp_milp(
    c: np.ndarray,
    A_csc: sparse.csc_matrix,
    row_lb: np.ndarray,
    row_ub: np.ndarray,
    col_lb: np.ndarray,
    col_ub: np.ndarray,
    integrality: np.ndarray | None = None,
    time_limit: float = 10.0,
    mip_rel_gap: float = 1e-8,
    warm_start: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve LP or MILP with deterministic single-threaded HiGHS (`threads=1`, `random_seed=0`)."""
    t0 = time.perf_counter()
    n_col = len(c)
    n_row = A_csc.shape[0]
    if n_col == 0:
        return {
            "status": "kOptimal",
            "optimal": True,
            "obj_val": 0.0,
            "dual_bound": 0.0,
            "mip_gap": 0.0,
            "mip_node_count": 0,
            "x": np.zeros(0, dtype=np.float64),
            "wall_clock_s": time.perf_counter() - t0,
        }

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("time_limit", max(0.01, float(time_limit)))
    h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
    h.setOptionValue("mip_abs_gap", 1e-8)

    lp = highspy.HighsLp()
    lp.num_col_ = int(n_col)
    lp.num_row_ = int(n_row)
    lp.col_cost_ = np.asarray(c, dtype=np.float64)
    lp.col_lower_ = np.asarray(col_lb, dtype=np.float64)
    lp.col_upper_ = np.asarray(col_ub, dtype=np.float64)
    rlb = np.asarray(row_lb, dtype=np.float64)
    rub = np.asarray(row_ub, dtype=np.float64)
    lp.row_lower_ = np.where(np.isneginf(rlb), -highspy.kHighsInf, rlb)
    lp.row_upper_ = np.where(np.isposinf(rub), highspy.kHighsInf, rub)

    A_c = A_csc.tocsc()
    A_c.sort_indices()
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A_c.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A_c.indices.astype(np.int32)
    lp.a_matrix_.value_ = A_c.data.astype(np.float64)

    is_mip = integrality is not None and bool(np.any(np.asarray(integrality) != 0))
    if is_mip:
        integ_arr = np.asarray(integrality, dtype=np.int64)
        lp.integrality_ = [
            highspy.HighsVarType.kInteger if int(v) != 0 else highspy.HighsVarType.kContinuous
            for v in integ_arr
        ]

    h.passModel(lp)
    if is_mip and warm_start is not None and len(warm_start) == n_col:
        ws = highspy.HighsSolution()
        ws.col_value = np.asarray(warm_start, dtype=np.float64).tolist()
        h.setSolution(ws)

    h.run()
    wall = time.perf_counter() - t0
    st = h.getModelStatus()
    info = h.getInfo()
    sol = h.getSolution()
    x_val = np.asarray(sol.col_value, dtype=np.float64) if len(sol.col_value) == n_col else None
    optimal = st == highspy.HighsModelStatus.kOptimal
    obj_val = float(info.objective_function_value) if x_val is not None and np.isfinite(info.objective_function_value) else float("nan")
    if is_mip:
        dual_bound = float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else float("nan")
        mip_gap = 0.0 if optimal else (float(info.mip_gap) if np.isfinite(info.mip_gap) else float("inf"))
        nodes = int(info.mip_node_count)
    else:
        dual_bound = obj_val
        mip_gap = 0.0 if optimal else float("inf")
        nodes = 0

    return {
        "status": st.name,
        "optimal": bool(optimal),
        "obj_val": obj_val,
        "dual_bound": dual_bound,
        "mip_gap": mip_gap,
        "mip_node_count": nodes,
        "x": x_val,
        "wall_clock_s": wall,
    }


def _append_oh_constraints(
    inst: MultiTierInstance,
    rows: list[int],
    cols: list[int],
    vals: list[float],
    rlb: list[float],
    rub: list[float],
    row_id: int,
) -> int:
    S, K = inst.n_slots, inst.K
    for con in inst.constraints:
        for s in range(S):
            for k in range(K):
                coeff = float(con.tier_table[s, k])
                if abs(coeff) > 1e-15:
                    rows.append(row_id)
                    cols.append(s * K + k)
                    vals.append(coeff)
        if con.sense == "le":
            rlb.append(-np.inf)
            rub.append(con.rhs)
        elif con.sense == "ge":
            rlb.append(con.rhs)
            rub.append(np.inf)
        else:
            rlb.append(con.rhs)
            rub.append(con.rhs)
        row_id += 1
    return row_id


def solve_oh_mccormick(
    inst: MultiTierInstance,
    solve_milp: bool = False,
    time_limit: float = 10.0,
) -> dict[str, Any]:
    """One-Hot McCormick/Fortet LP relaxation and optional MILP without simplotope
    marginal sum equalities [Sec. 4.1].
    """
    if inst.T != 1:
        raise ValueError("solve_oh_mccormick expects a single-period (T=1) MultiTierInstance.")
    M, K = inst.M, inst.K
    n_z = M * K
    pair_entries: list[tuple[int, int, int, int, float]] = []
    for (i, j) in sorted(inst.pair_kernels):
        W_ij = inst.pair_kernels[(i, j)]
        for a in range(K):
            for b in range(K):
                w_val = float(W_ij[a, b])
                if abs(w_val) > 1e-12:
                    pair_entries.append((i, j, a, b, w_val))

    n_tot = n_z + len(pair_entries)
    c = np.zeros(n_tot, dtype=np.float64)
    c[:n_z] = -inst.pi.reshape(-1)
    for idx_w, (_, _, _, _, w_val) in enumerate(pair_entries):
        c[n_z + idx_w] = -w_val

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rlb: list[float] = []
    rub: list[float] = []
    row_id = 0

    for i in range(M):
        for k in range(K):
            rows.append(row_id)
            cols.append(i * K + k)
            vals.append(1.0)
        rlb.append(1.0)
        rub.append(1.0)
        row_id += 1

    row_id = _append_oh_constraints(inst, rows, cols, vals, rlb, rub, row_id)

    for idx_w, (i, j, a, b, w_val) in enumerate(pair_entries):
        wc = n_z + idx_w
        zi, zj = i * K + a, j * K + b
        if w_val > 0.0:
            rows.extend([row_id, row_id])
            cols.extend([wc, zi])
            vals.extend([1.0, -1.0])
            rlb.append(-np.inf)
            rub.append(0.0)
            row_id += 1
            rows.extend([row_id, row_id])
            cols.extend([wc, zj])
            vals.extend([1.0, -1.0])
            rlb.append(-np.inf)
            rub.append(0.0)
            row_id += 1
        else:
            rows.extend([row_id, row_id, row_id])
            cols.extend([zi, zj, wc])
            vals.extend([1.0, 1.0, -1.0])
            rlb.append(-np.inf)
            rub.append(1.0)
            row_id += 1

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_id, n_tot), dtype=np.float64)
    clb, cub = np.zeros(n_tot, dtype=np.float64), np.ones(n_tot, dtype=np.float64)
    lp_res = solve_highs_lp_milp(c, A, np.asarray(rlb), np.asarray(rub), clb, cub, time_limit=time_limit)
    out: dict[str, Any] = {
        "lp_ub": float(inst.const_offset - lp_res["obj_val"]) if np.isfinite(lp_res["obj_val"]) else float("nan"),
        "lp_time_s": lp_res["wall_clock_s"],
        "lp_status": lp_res["status"],
        "n_vars": n_tot,
        "n_rows": row_id,
    }
    if solve_milp:
        integ = np.zeros(n_tot, dtype=np.int64)
        integ[:n_z] = 1
        mip = solve_highs_lp_milp(c, A, np.asarray(rlb), np.asarray(rub), clb, cub, integrality=integ, time_limit=time_limit)
        tiers = np.argmax(np.round(mip["x"][:n_z]).astype(np.int64).reshape(M, K), axis=1) if mip["x"] is not None else None
        out.update({
            "milp_profit": inst.evaluate_profit(tiers) if tiers is not None else float("nan"),
            "milp_dual_bound": float(inst.const_offset - mip["dual_bound"]) if np.isfinite(mip["dual_bound"]) else float("nan"),
            "milp_optimal": mip["optimal"],
            "milp_time_s": mip["wall_clock_s"],
            "milp_tiers": tiers,
        })
    return out


def _build_stair0_matrices(inst: MultiTierInstance) -> dict[str, Any]:
    """Assemble exact pairwise simplotope marginal LP (Stair-0) [Sec. 4.1]."""
    M, K = inst.M, inst.K
    edges = sorted(inst.pair_kernels)
    n_z = M * K
    n_tot = n_z + len(edges) * K * K

    c = np.zeros(n_tot, dtype=np.float64)
    c[:n_z] = -inst.pi.reshape(-1)
    for e_idx, (i, j) in enumerate(edges):
        base = n_z + e_idx * K * K
        c[base : base + K * K] = -inst.pair_kernels[(i, j)].reshape(-1)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rlb: list[float] = []
    rub: list[float] = []
    row_id = 0

    for i in range(M):
        for k in range(K):
            rows.append(row_id)
            cols.append(i * K + k)
            vals.append(1.0)
        rlb.append(1.0)
        rub.append(1.0)
        row_id += 1

    # Pairwise edge-hull equations: sum_b w_{e,a,b} = z_{i,a} and sum_a w_{e,a,b} = z_{j,b}.
    for e_idx, (i, j) in enumerate(edges):
        base = n_z + e_idx * K * K
        for a in range(K):
            for b in range(K):
                rows.append(row_id)
                cols.append(base + a * K + b)
                vals.append(1.0)
            rows.append(row_id)
            cols.append(i * K + a)
            vals.append(-1.0)
            rlb.append(0.0)
            rub.append(0.0)
            row_id += 1
        for b in range(K):
            for a in range(K):
                rows.append(row_id)
                cols.append(base + a * K + b)
                vals.append(1.0)
            rows.append(row_id)
            cols.append(j * K + b)
            vals.append(-1.0)
            rlb.append(0.0)
            rub.append(0.0)
            row_id += 1

    row_id = _append_oh_constraints(inst, rows, cols, vals, rlb, rub, row_id)
    return {
        "c": c,
        "rows": rows,
        "cols": cols,
        "vals": vals,
        "rlb": rlb,
        "rub": rub,
        "n_rows": row_id,
        "n_tot": n_tot,
        "n_z": n_z,
        "edges": edges,
        "edge_to_idx": {e: idx for idx, e in enumerate(edges)},
    }


def solve_stair0(
    inst: MultiTierInstance,
    solve_milp: bool = False,
    time_limit: float = 10.0,
) -> dict[str, Any]:
    """Stair-0 simplotope pairwise-hull LP relaxation and optional MILP [Sec. 4.1]."""
    if inst.T != 1:
        raise ValueError("solve_stair0 expects a single-period (T=1) MultiTierInstance.")
    data = _build_stair0_matrices(inst)
    n_tot, n_z, n_rows = data["n_tot"], data["n_z"], data["n_rows"]
    A = sparse.csc_matrix((data["vals"], (data["rows"], data["cols"])), shape=(n_rows, n_tot), dtype=np.float64)
    clb, cub = np.zeros(n_tot, dtype=np.float64), np.ones(n_tot, dtype=np.float64)

    lp_res = solve_highs_lp_milp(data["c"], A, np.asarray(data["rlb"]), np.asarray(data["rub"]), clb, cub, time_limit=time_limit)
    out: dict[str, Any] = {
        "lp_ub": float(inst.const_offset - lp_res["obj_val"]) if np.isfinite(lp_res["obj_val"]) else float("nan"),
        "lp_time_s": lp_res["wall_clock_s"],
        "lp_status": lp_res["status"],
        "lp_x": lp_res["x"],
        "n_vars": n_tot,
        "n_rows": n_rows,
    }
    if solve_milp:
        integ = np.zeros(n_tot, dtype=np.int64)
        integ[:n_z] = 1
        mip = solve_highs_lp_milp(data["c"], A, np.asarray(data["rlb"]), np.asarray(data["rub"]), clb, cub, integrality=integ, time_limit=time_limit)
        tiers = np.argmax(np.round(mip["x"][:n_z]).astype(np.int64).reshape(inst.M, inst.K), axis=1) if mip["x"] is not None else None
        out.update({
            "milp_profit": inst.evaluate_profit(tiers) if tiers is not None else float("nan"),
            "milp_dual_bound": float(inst.const_offset - mip["dual_bound"]) if np.isfinite(mip["dual_bound"]) else float("nan"),
            "milp_gap": mip["mip_gap"],
            "milp_nodes": mip["mip_node_count"],
            "milp_optimal": mip["optimal"],
            "milp_time_s": mip["wall_clock_s"],
            "milp_tiers": tiers,
        })
    return out


def solve_stair1(
    inst: MultiTierInstance,
    solve_milp: bool = False,
    time_limit: float = 10.0,
    max_tri_cuts: int = 800,
    max_rlt_cuts: int = 500,
    viol_tol: float = 1e-5,
) -> dict[str, Any]:
    """Stair-1 LP (and optional MILP): Stair-0 plus one round of Padberg simplotope
    triangle cuts and ancilla-free constraint RLT-1 cuts [Sec. 4.1-4.2].
    """
    if inst.T != 1:
        raise ValueError("solve_stair1 expects a single-period (T=1) MultiTierInstance.")
    t0 = time.perf_counter()
    M, K = inst.M, inst.K
    data = _build_stair0_matrices(inst)
    n_tot, n_z = data["n_tot"], data["n_z"]
    edges, edge_to_idx = data["edges"], data["edge_to_idx"]

    A0 = sparse.csc_matrix((data["vals"], (data["rows"], data["cols"])), shape=(data["n_rows"], n_tot), dtype=np.float64)
    clb, cub = np.zeros(n_tot, dtype=np.float64), np.ones(n_tot, dtype=np.float64)
    lp0 = solve_highs_lp_milp(data["c"], A0, np.asarray(data["rlb"]), np.asarray(data["rub"]), clb, cub, time_limit=time_limit)
    if lp0["x"] is None:
        return {"lp_ub": float("nan"), "lp_time_s": time.perf_counter() - t0, "n_tri_cuts": 0, "n_rlt_cuts": 0}

    x0 = lp0["x"]
    z0 = x0[:n_z].reshape(M, K)
    W0 = {e: x0[n_z + idx * K * K : n_z + (idx + 1) * K * K].reshape(K, K) for idx, e in enumerate(edges)}

    subsets: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for a in range(K):
        t = (a,)
        if t not in seen:
            subsets.append(t)
            seen.add(t)
    for r in range(1, K):
        t = tuple(range(r, K))
        if t not in seen:
            subsets.append(t)
            seen.add(t)
    n_sub = len(subsets)
    S_mat = np.zeros((n_sub, K), dtype=np.float64)
    for s_idx, tup in enumerate(subsets):
        for k in tup:
            S_mat[s_idx, k] = 1.0

    X_sub = z0 @ S_mat.T
    Y_sub = {e: S_mat @ wmat @ S_mat.T for e, wmat in W0.items()}

    adj_sets = [set(inst.neighbors(i)) for i in range(M)]
    triangles = [
        (i, j, l)
        for i in range(M)
        for j in sorted(adj_sets[i]) if j > i
        for l in sorted(adj_sets[i].intersection(adj_sets[j])) if l > j
    ]

    tri_cands: list[tuple[float, int, int, int, int, int, int, int]] = []
    use_3d = len(triangles) * (n_sub ** 3) <= 250_000
    for i, j, l in triangles:
        Yij, Yil, Yjl = Y_sub[(i, j)], Y_sub[(i, l)], Y_sub[(j, l)]
        Xi, Xj, Xl = X_sub[i], X_sub[j], X_sub[l]
        if use_3d:
            v0 = Yij[:, :, None] + Yil[:, None, :] - Yjl[None, :, :] - Xi[:, None, None]
            v1 = Yij[:, :, None] + Yjl[None, :, :] - Yil[:, None, :] - Xj[None, :, None]
            v2 = Yil[:, None, :] + Yjl[None, :, :] - Yij[:, :, None] - Xl[None, None, :]
            v3 = Xi[:, None, None] + Xj[None, :, None] + Xl[None, None, :] - Yij[:, :, None] - Yil[:, None, :] - Yjl[None, :, :] - 1.0
            for f_type, v_arr in enumerate((v0, v1, v2, v3)):
                if float(np.max(v_arr)) > viol_tol:
                    flat = v_arr.ravel()
                    hot = np.nonzero(flat > viol_tol)[0]
                    if len(hot) > 8:
                        hot = hot[np.argpartition(-flat[hot], 8)[:8]]
                    for fidx in hot:
                        si, rem = divmod(int(fidx), n_sub * n_sub)
                        sj, sl = divmod(rem, n_sub)
                        tri_cands.append((float(flat[fidx]), f_type, i, j, l, si, sj, sl))
        else:
            for s in range(n_sub):
                yij, yil, yjl = float(Yij[s, s]), float(Yil[s, s]), float(Yjl[s, s])
                xi, xj, xl = float(Xi[s]), float(Xj[s]), float(Xl[s])
                for f_type, vv in enumerate((
                    yij + yil - yjl - xi,
                    yij + yjl - yil - xj,
                    yil + yjl - yij - xl,
                    xi + xj + xl - yij - yil - yjl - 1.0,
                )):
                    if vv > viol_tol:
                        tri_cands.append((vv, f_type, i, j, l, s, s, s))

    tri_cands.sort(key=lambda x: -x[0])
    tri_cands = tri_cands[:max_tri_cuts]

    rlt_cands: list[tuple[float, str, int, int, int]] = []
    for c_idx, con in enumerate(inst.constraints):
        if np.any(con.tier_table < -1e-12):
            continue
        for i in range(M):
            nbrs_i = list(adj_sets[i])
            non_nbrs_i = [j for j in range(M) if j != i and j not in adj_sets[i]]
            for a in range(K):
                z_ia = float(z0[i, a])
                w_sum = 0.0
                z_nbr_sum = 0.0
                for j in nbrs_i:
                    w_blk = W0[(i, j)] if i < j else W0[(j, i)].T
                    w_sum += float(np.dot(con.tier_table[j], w_blk[a]))
                    z_nbr_sum += float(np.dot(con.tier_table[j], z0[j]))
                if con.sense in ("le", "eq"):
                    v1 = (float(con.tier_table[i, a]) - con.rhs) * z_ia + w_sum
                    if v1 > viol_tol:
                        rlt_cands.append((v1, "le_z", c_idx, i, a))
                    v2 = (z_nbr_sum - w_sum) - con.rhs * (1.0 - z_ia)
                    if v2 > viol_tol:
                        rlt_cands.append((v2, "le_1mz", c_idx, i, a))
                if con.sense in ("ge", "eq"):
                    non_nbr_sum = sum(float(np.dot(con.tier_table[j], z0[j])) for j in non_nbrs_i)
                    v3 = con.rhs * z_ia - (float(con.tier_table[i, a]) * z_ia + w_sum + non_nbr_sum)
                    if v3 > viol_tol:
                        rlt_cands.append((v3, "ge_z", c_idx, i, a))
    rlt_cands.sort(key=lambda x: -x[0])
    rlt_cands = rlt_cands[:max_rlt_cuts]

    rows = list(data["rows"])
    cols = list(data["cols"])
    vals = list(data["vals"])
    rlb = list(data["rlb"])
    rub = list(data["rub"])
    row_id = data["n_rows"]

    def add_pair_block(rid: int, u: int, v: int, su: tuple[int, ...], sv: tuple[int, ...], coef: float) -> None:
        if u < v:
            base = n_z + edge_to_idx[(u, v)] * K * K
            for a in su:
                for b in sv:
                    rows.append(rid)
                    cols.append(base + a * K + b)
                    vals.append(coef)
        else:
            base = n_z + edge_to_idx[(v, u)] * K * K
            for a in su:
                for b in sv:
                    rows.append(rid)
                    cols.append(base + b * K + a)
                    vals.append(coef)

    for _, f_type, i, j, l, si, sj, sl in tri_cands:
        Si, Sj, Sl = subsets[si], subsets[sj], subsets[sl]
        if f_type == 0:
            add_pair_block(row_id, i, j, Si, Sj, 1.0)
            add_pair_block(row_id, i, l, Si, Sl, 1.0)
            add_pair_block(row_id, j, l, Sj, Sl, -1.0)
            for a in Si:
                rows.append(row_id); cols.append(i * K + a); vals.append(-1.0)
            rlb.append(-np.inf); rub.append(0.0)
        elif f_type == 1:
            add_pair_block(row_id, i, j, Si, Sj, 1.0)
            add_pair_block(row_id, j, l, Sj, Sl, 1.0)
            add_pair_block(row_id, i, l, Si, Sl, -1.0)
            for b in Sj:
                rows.append(row_id); cols.append(j * K + b); vals.append(-1.0)
            rlb.append(-np.inf); rub.append(0.0)
        elif f_type == 2:
            add_pair_block(row_id, i, l, Si, Sl, 1.0)
            add_pair_block(row_id, j, l, Sj, Sl, 1.0)
            add_pair_block(row_id, i, j, Si, Sj, -1.0)
            for ck in Sl:
                rows.append(row_id); cols.append(l * K + ck); vals.append(-1.0)
            rlb.append(-np.inf); rub.append(0.0)
        else:
            for a in Si:
                rows.append(row_id); cols.append(i * K + a); vals.append(1.0)
            for b in Sj:
                rows.append(row_id); cols.append(j * K + b); vals.append(1.0)
            for ck in Sl:
                rows.append(row_id); cols.append(l * K + ck); vals.append(1.0)
            add_pair_block(row_id, i, j, Si, Sj, -1.0)
            add_pair_block(row_id, i, l, Si, Sl, -1.0)
            add_pair_block(row_id, j, l, Sj, Sl, -1.0)
            rlb.append(-np.inf); rub.append(1.0)
        row_id += 1

    for _, kind, c_idx, i, a in rlt_cands:
        con = inst.constraints[c_idx]
        nbrs_i = sorted(adj_sets[i])
        non_nbrs_i = [j for j in range(M) if j != i and j not in adj_sets[i]]
        if kind == "le_z":
            rows.append(row_id); cols.append(i * K + a); vals.append(float(con.tier_table[i, a]) - con.rhs)
            for j in nbrs_i:
                base = n_z + edge_to_idx[(min(i, j), max(i, j))] * K * K
                for b in range(K):
                    cf = float(con.tier_table[j, b])
                    if abs(cf) > 1e-15:
                        rows.append(row_id)
                        cols.append(base + (a * K + b if i < j else b * K + a))
                        vals.append(cf)
            rlb.append(-np.inf); rub.append(0.0)
        elif kind == "le_1mz":
            rows.append(row_id); cols.append(i * K + a); vals.append(-con.rhs)
            for j in nbrs_i:
                base = n_z + edge_to_idx[(min(i, j), max(i, j))] * K * K
                for b in range(K):
                    cf = float(con.tier_table[j, b])
                    if abs(cf) > 1e-15:
                        rows.append(row_id); cols.append(j * K + b); vals.append(cf)
                        rows.append(row_id)
                        cols.append(base + (a * K + b if i < j else b * K + a))
                        vals.append(-cf)
            rlb.append(-np.inf); rub.append(con.rhs)
        else:
            rows.append(row_id); cols.append(i * K + a); vals.append(con.rhs - float(con.tier_table[i, a]))
            for j in nbrs_i:
                base = n_z + edge_to_idx[(min(i, j), max(i, j))] * K * K
                for b in range(K):
                    cf = float(con.tier_table[j, b])
                    if abs(cf) > 1e-15:
                        rows.append(row_id)
                        cols.append(base + (a * K + b if i < j else b * K + a))
                        vals.append(-cf)
            for j in non_nbrs_i:
                for b in range(K):
                    cf = float(con.tier_table[j, b])
                    if abs(cf) > 1e-15:
                        rows.append(row_id); cols.append(j * K + b); vals.append(-cf)
            rlb.append(-np.inf); rub.append(0.0)
        row_id += 1

    A1 = sparse.csc_matrix((vals, (rows, cols)), shape=(row_id, n_tot), dtype=np.float64)
    lp1 = solve_highs_lp_milp(data["c"], A1, np.asarray(rlb), np.asarray(rub), clb, cub, time_limit=time_limit)
    out: dict[str, Any] = {
        "lp_ub": float(inst.const_offset - lp1["obj_val"]) if np.isfinite(lp1["obj_val"]) else float("nan"),
        "lp_time_s": time.perf_counter() - t0,
        "lp_status": lp1["status"],
        "n_tri_cuts": len(tri_cands),
        "n_rlt_cuts": len(rlt_cands),
        "n_rows": row_id,
    }
    if solve_milp:
        integ = np.zeros(n_tot, dtype=np.int64)
        integ[:n_z] = 1
        mip = solve_highs_lp_milp(data["c"], A1, np.asarray(rlb), np.asarray(rub), clb, cub, integrality=integ, time_limit=time_limit)
        tiers = np.argmax(np.round(mip["x"][:n_z]).astype(np.int64).reshape(M, K), axis=1) if mip["x"] is not None else None
        out.update({
            "milp_profit": inst.evaluate_profit(tiers) if tiers is not None else float("nan"),
            "milp_dual_bound": float(inst.const_offset - mip["dual_bound"]) if np.isfinite(mip["dual_bound"]) else float("nan"),
            "milp_optimal": mip["optimal"],
            "milp_time_s": mip["wall_clock_s"],
            "milp_tiers": tiers,
        })
    return out


def solve_compact_bilinear(
    inst: MultiTierInstance,
    solve_lp: bool = True,
    solve_milp: bool = True,
    time_limit: float = 10.0,
    mip_rel_gap: float = 1e-7,
    tier_bounds: Sequence[tuple[int, int]] | None = None,
    warm_start_tiers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compact O(K |E|) disaggregated bilinear LP/MILP formulation [Sec. 4.1, 4.3].

    For non-additive kernels (rank_cent > 1), projects onto the Frobenius-optimal rank-1
    surrogate via `project_to_compact_bilinear`, reporting both surrogate and true profits.
    """
    t0 = time.perf_counter()
    if inst.is_bilinear and inst.Gamma is not None:
        work_inst = inst
        proj_stats = {"rel_frob_err_raw": 0.0, "rel_frob_err_centered": 0.0, "mean_centered_rank": 1.0, "max_centered_rank": 1}
        is_exact = True
    else:
        work_inst, proj_stats = project_to_compact_bilinear(inst)
        is_exact = False

    M, K = work_inst.M, work_inst.K
    d = work_inst.discounts
    bounds_list = [(0, K - 1) for _ in range(M)] if tier_bounds is None else list(tier_bounds)
    fixed_skus = {i: int(kmin) for i, (kmin, kmax) in enumerate(bounds_list) if kmin == kmax}
    free_skus = [i for i, (kmin, kmax) in enumerate(bounds_list) if kmin < kmax]

    const_eff = float(work_inst.const_offset)
    pi_eff = work_inst.pi.copy()
    for i, ki in fixed_skus.items():
        const_eff += float(pi_eff[i, ki])

    active_edges: list[tuple[int, int, float]] = []
    assert work_inst.Gamma is not None
    for (i, j) in sorted(work_inst.pair_kernels):
        g_ij = float(work_inst.Gamma[i, j])
        if abs(g_ij) <= 1e-15:
            continue
        i_fix, j_fix = i in fixed_skus, j in fixed_skus
        if i_fix and j_fix:
            const_eff += g_ij * float(d[fixed_skus[i]] * d[fixed_skus[j]])
        elif i_fix:
            pi_eff[j, :] += g_ij * float(d[fixed_skus[i]]) * d
        elif j_fix:
            pi_eff[i, :] += g_ij * float(d[fixed_skus[j]]) * d
        else:
            active_edges.append((i, j, g_ij))

    if not free_skus:
        tiers = np.array([fixed_skus[i] for i in range(M)], dtype=np.int64)
        surr_p = work_inst.evaluate_profit(tiers)
        return {
            "is_exact_formulation": is_exact,
            "proj_stats": proj_stats,
            "lp_ub": surr_p,
            "lp_time_s": time.perf_counter() - t0,
            "milp_profit": inst.evaluate_profit(tiers),
            "milp_surrogate_profit": surr_p,
            "milp_dual_bound": surr_p,
            "milp_optimal": True,
            "milp_time_s": time.perf_counter() - t0,
            "milp_tiers": tiers,
            "n_vars": 0,
            "n_rows": 0,
            "feasible": inst.is_feasible(tiers),
        }

    sku_col: dict[tuple[int, int], int] = {}
    col_cnt = 0
    for i in free_skus:
        for k in range(bounds_list[i][0], bounds_list[i][1] + 1):
            sku_col[(i, k)] = col_cnt
            col_cnt += 1
    n_z = col_cnt

    edge_meta: list[tuple[int, int, float, int]] = []
    v_cnt = 0
    for i, j, g_ij in active_edges:
        li = bounds_list[i][1] - bounds_list[i][0] + 1
        lj = bounds_list[j][1] - bounds_list[j][0] + 1
        if li <= lj:
            edge_meta.append((i, j, g_ij, n_z + v_cnt))
            v_cnt += li
        else:
            edge_meta.append((j, i, g_ij, n_z + v_cnt))
            v_cnt += lj

    n_tot = n_z + v_cnt
    c = np.zeros(n_tot, dtype=np.float64)
    for (i, k), col_idx in sku_col.items():
        c[col_idx] = -pi_eff[i, k]

    clb, cub = np.zeros(n_tot, dtype=np.float64), np.ones(n_tot, dtype=np.float64)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rlb: list[float] = []
    rub: list[float] = []
    row_id = 0

    for i in free_skus:
        for k in range(bounds_list[i][0], bounds_list[i][1] + 1):
            rows.append(row_id); cols.append(sku_col[(i, k)]); vals.append(1.0)
        rlb.append(1.0); rub.append(1.0)
        row_id += 1

    for piv, oth, g_ij, v_start in edge_meta:
        pmin, pmax = bounds_list[piv]
        omin, omax = bounds_list[oth]
        d_omin, d_omax = float(d[omin]), float(d[omax])

        for off, k in enumerate(range(pmin, pmax + 1)):
            v_col = v_start + off
            c[v_col] = -g_ij * float(d[k])
            cub[v_col] = d_omax
            rows.append(row_id); cols.append(v_col); vals.append(1.0)
        for b in range(omin, omax + 1):
            if d[b] != 0.0:
                rows.append(row_id); cols.append(sku_col[(oth, b)]); vals.append(-float(d[b]))
        rlb.append(0.0); rub.append(0.0)
        row_id += 1

        for off, k in enumerate(range(pmin, pmax + 1)):
            v_col = v_start + off
            z_col = sku_col[(piv, k)]
            rows.extend([row_id, row_id]); cols.extend([v_col, z_col]); vals.extend([1.0, -d_omax])
            rlb.append(-np.inf); rub.append(0.0)
            row_id += 1
            if d_omin > 0.0:
                rows.extend([row_id, row_id]); cols.extend([v_col, z_col]); vals.extend([1.0, -d_omin])
                rlb.append(0.0); rub.append(np.inf)
                row_id += 1

    for con in work_inst.constraints:
        used = sum(float(con.tier_table[i, ki]) for i, ki in fixed_skus.items())
        rhs_rem = con.rhs - used
        has_nz = False
        for i in free_skus:
            for k in range(bounds_list[i][0], bounds_list[i][1] + 1):
                cf = float(con.tier_table[i, k])
                if abs(cf) > 1e-15:
                    rows.append(row_id); cols.append(sku_col[(i, k)]); vals.append(cf)
                    has_nz = True
        if has_nz:
            if con.sense == "le":
                rlb.append(-np.inf); rub.append(rhs_rem)
            elif con.sense == "ge":
                rlb.append(rhs_rem); rub.append(np.inf)
            else:
                rlb.append(rhs_rem); rub.append(rhs_rem)
            row_id += 1

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_id, n_tot), dtype=np.float64)
    out: dict[str, Any] = {
        "is_exact_formulation": is_exact,
        "proj_stats": proj_stats,
        "n_vars": n_tot,
        "n_rows": row_id,
    }
    if solve_lp:
        lp_res = solve_highs_lp_milp(c, A, np.asarray(rlb), np.asarray(rub), clb, cub, time_limit=time_limit)
        out["lp_ub"] = float(const_eff - lp_res["obj_val"]) if np.isfinite(lp_res["obj_val"]) else float("nan")
        out["lp_time_s"] = lp_res["wall_clock_s"]
        out["lp_status"] = lp_res["status"]

    if solve_milp:
        integ = np.zeros(n_tot, dtype=np.int64)
        integ[:n_z] = 1
        ws_vec = None
        if warm_start_tiers is not None:
            ws_k = np.asarray(warm_start_tiers, dtype=np.int64)
            if all(bounds_list[i][0] <= int(ws_k[i]) <= bounds_list[i][1] for i in free_skus):
                ws_vec = np.zeros(n_tot, dtype=np.float64)
                for i in free_skus:
                    ws_vec[sku_col[(i, int(ws_k[i]))]] = 1.0
                for piv, oth, _, v_start in edge_meta:
                    ws_vec[v_start + int(ws_k[piv]) - bounds_list[piv][0]] = float(d[int(ws_k[oth])])
        mip = solve_highs_lp_milp(
            c, A, np.asarray(rlb), np.asarray(rub), clb, cub,
            integrality=integ, time_limit=time_limit, mip_rel_gap=mip_rel_gap, warm_start=ws_vec,
        )
        tiers = None
        if mip["x"] is not None:
            tiers = np.zeros(M, dtype=np.int64)
            for i, ki in fixed_skus.items():
                tiers[i] = ki
            for i in free_skus:
                kmin, kmax = bounds_list[i]
                tiers[i] = max(range(kmin, kmax + 1), key=lambda k: float(mip["x"][sku_col[(i, k)]]))
        out.update({
            "milp_profit": inst.evaluate_profit(tiers) if tiers is not None else float("nan"),
            "milp_surrogate_profit": work_inst.evaluate_profit(tiers) if tiers is not None else float("nan"),
            "milp_dual_bound": float(const_eff - mip["dual_bound"]) if np.isfinite(mip["dual_bound"]) else float("nan"),
            "milp_gap": mip["mip_gap"],
            "milp_nodes": mip["mip_node_count"],
            "milp_optimal": mip["optimal"],
            "milp_time_s": mip["wall_clock_s"],
            "milp_tiers": tiers,
            "feasible": inst.is_feasible(tiers) if tiers is not None else False,
        })
    return out


def separate_sdp_triangle_cuts(
    u_val: np.ndarray,
    X_val: np.ndarray,
    max_cuts: int = 450,
    viol_tol: float = 1e-4,
) -> list[tuple[int, int, int, int]]:
    """Separate violated 2-variable McCormick (types 10-13) and 3-variable Padberg/BiqBin
    triangle inequalities (types 0-3) on lifted DW moment matrix (u, X) [Sec. 4.1].
    """
    n = len(u_val)
    cands: list[tuple[float, int, int, int, int]] = []

    iu, ju = np.triu_indices(n, k=1)
    x_ij, ui, uj = X_val[iu, ju], u_val[iu], u_val[ju]
    for ctype, v_arr in ((10, -x_ij), (11, x_ij - ui), (12, x_ij - uj), (13, ui + uj - x_ij - 1.0)):
        for idx in np.nonzero(v_arr > viol_tol)[0]:
            cands.append((float(v_arr[idx]), ctype, int(iu[idx]), int(ju[idx]), -1))

    for p in range(n - 2):
        idx_rest = np.arange(p + 1, n)
        m_r = len(idx_rest)
        Xpq = X_val[p, idx_rest]
        Xqr = X_val[np.ix_(idx_rest, idx_rest)]
        up = float(u_val[p])
        uq = u_val[idx_rest]
        qi, ri = np.triu_indices(m_r, k=1)
        xpq, xpr, xqr = Xpq[qi], Xpq[ri], Xqr[qi, ri]
        u_q, u_r = uq[qi], uq[ri]

        for ctype, v_arr in (
            (0, xpq + xpr - xqr - up),
            (1, xpq + xqr - xpr - u_q),
            (2, xpr + xqr - xpq - u_r),
            (3, up + u_q + u_r - xpq - xpr - xqr - 1.0),
        ):
            if v_arr.size > 0 and float(np.max(v_arr)) > viol_tol:
                hot = np.nonzero(v_arr > viol_tol)[0]
                if len(hot) > 10:
                    hot = hot[np.argpartition(-v_arr[hot], 10)[:10]]
                for h_idx in hot:
                    cands.append((float(v_arr[h_idx]), ctype, p, int(idx_rest[qi[h_idx]]), int(idx_rest[ri[h_idx]])))

    cands.sort(key=lambda t: -t[0])
    return [(ct, p, q, r) for _, ct, p, q, r in cands[:max_cuts]]


def solve_dw_sdp_tri(
    inst: MultiTierInstance,
    max_rounds: int = 2,
    tri_cuts_per_round: int = 120,
    rlt_cuts_per_round: int = 80,
    backend: str = "clarabel",
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Solve compact Domain-Wall Shor SDP and SDP+TRI (with intra-SKU identities
    X_{(i,r),(i,s)} = u_{i,s}, Padberg triangles, and lifted constraint RLT-1 cuts)
    [Sec. 4.1-4.2].

    `backend="clarabel"` solves the dual conic form directly via Clarabel;
    `backend="cvxpy"` builds the equivalent primal problem through CVXPY + Clarabel.
    """
    if backend not in ("clarabel", "cvxpy"):
        raise ValueError(f"Unsupported SDP backend: {backend!r}")
    if backend == "cvxpy":
        return _solve_dw_sdp_tri_cvxpy(inst, max_rounds=max_rounds, tri_cuts_per_round=tri_cuts_per_round, rlt_cuts_per_round=rlt_cuts_per_round, tol=tol)
    return _solve_dw_sdp_tri_clarabel(inst, max_rounds=max_rounds, tri_cuts_per_round=tri_cuts_per_round, rlt_cuts_per_round=rlt_cuts_per_round, tol=tol)


def _solve_dw_sdp_tri_clarabel(
    inst: MultiTierInstance,
    max_rounds: int,
    tri_cuts_per_round: int,
    rlt_cuts_per_round: int,
    tol: float,
) -> dict[str, Any]:
    import clarabel

    t0 = time.perf_counter()
    dw = inst.to_dw_qubo(include_monotonicity=False)
    n, d_w = dw["n_dw"], dw["d_w"]
    n_slots = inst.n_slots
    c_min, W_up = dw["c_dw"], dw["W_dw_upper"]
    Q_min = 0.5 * (W_up + W_up.T)
    np.fill_diagonal(Q_min, 0.0)
    const_dw = float(dw["const_dw"])
    A_dw, b_dw = dw["A_dw"], dw["b_dw"]

    N = n + 1
    n_svec = N * (N + 1) // 2
    sq2 = math.sqrt(2.0)

    def sidx(i: int, j: int) -> int:
        if i > j:
            i, j = j, i
        return j * (j + 1) // 2 + i

    b_C = np.zeros(n_svec, dtype=np.float64)
    for p in range(n):
        b_C[sidx(0, 1 + p)] = float(c_min[p]) / sq2
    nz_p, nz_q = np.nonzero(np.abs(np.triu(Q_min, 1)) > 1e-15)
    for p, q in zip(nz_p, nz_q):
        b_C[sidx(1 + int(p), 1 + int(q))] = sq2 * float(Q_min[p, q])

    pr: list[int] = []
    pc: list[int] = []
    pv: list[float] = []
    q_dual: list[float] = []
    col = 0

    pr.append(sidx(0, 0)); pc.append(col); pv.append(1.0); q_dual.append(-1.0); col += 1
    for p in range(n):
        pr.extend([sidx(1 + p, 1 + p), sidx(0, 1 + p)])
        pc.extend([col, col])
        pv.extend([1.0, -1.0 / sq2])
        q_dual.append(0.0)
        col += 1
    if d_w >= 2:
        for s in range(n_slots):
            base = s * d_w
            for r in range(d_w):
                for s_r in range(r + 1, d_w):
                    pr.extend([sidx(1 + base + r, 1 + base + s_r), sidx(0, 1 + base + s_r)])
                    pc.extend([col, col])
                    pv.extend([1.0 / sq2, -1.0 / sq2])
                    q_dual.append(0.0)
                    col += 1
    n_nu = col

    def add_ineq(entries: Sequence[tuple[int, float]], rhs: float) -> None:
        nonlocal col
        for idx_s, val_s in entries:
            if abs(val_s) > 1e-15:
                pr.append(int(idx_s)); pc.append(col); pv.append(-float(val_s))
        q_dual.append(float(rhs))
        col += 1

    for p in range(n):
        add_ineq([(sidx(0, 1 + p), -1.0 / sq2)], 0.0)
        add_ineq([(sidx(0, 1 + p), 1.0 / sq2)], 1.0)
    if d_w >= 2:
        for s in range(n_slots):
            base = s * d_w
            for r in range(d_w - 1):
                add_ineq([(sidx(0, 1 + base + r + 1), 1.0 / sq2), (sidx(0, 1 + base + r), -1.0 / sq2)], 0.0)
    for row_i in range(A_dw.shape[0]):
        nz = np.nonzero(np.abs(A_dw[row_i]) > 1e-12)[0]
        if nz.size > 0:
            add_ineq([(sidx(0, 1 + int(j)), float(A_dw[row_i, j]) / sq2) for j in nz], float(b_dw[row_i]))

    def _run_solver() -> tuple[float, np.ndarray, np.ndarray, str]:
        n_lam = col - n_nu
        A_psd = sparse.csc_matrix((pv, (pr, pc)), shape=(n_svec, col), dtype=np.float64)
        A_nn = sparse.hstack([sparse.csc_matrix((n_lam, n_nu)), -sparse.eye(n_lam, format="csc")], format="csc")
        A_all = sparse.vstack([A_nn, A_psd], format="csc")
        b_all = np.concatenate([np.zeros(n_lam, dtype=np.float64), b_C])
        P_zero = sparse.csc_matrix((col, col), dtype=np.float64)
        cones = [clarabel.NonnegativeConeT(n_lam), clarabel.PSDTriangleConeT(N)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = tol
        settings.tol_gap_rel = tol
        settings.tol_feas = min(tol, 1e-5)
        sol = clarabel.DefaultSolver(P_zero, np.asarray(q_dual, dtype=np.float64), A_all, b_all, cones, settings).solve()
        status_str = str(sol.status)
        if "Solved" not in status_str and "AlmostSolved" not in status_str:
            return float("nan"), np.zeros(n), np.zeros((n, n)), status_str
        z_psd = np.asarray(sol.z[n_lam:], dtype=np.float64)
        u_val = np.array([z_psd[sidx(0, 1 + p)] / sq2 for p in range(n)], dtype=np.float64)
        X_val = np.zeros((n, n), dtype=np.float64)
        for p in range(n):
            X_val[p, p] = z_psd[sidx(1 + p, 1 + p)]
            for q in range(p + 1, n):
                val = z_psd[sidx(1 + p, 1 + q)] / sq2
                X_val[p, q] = val
                X_val[q, p] = val
        return float(sol.obj_val) - const_dw, u_val, X_val, status_str

    sdp_ub, cur_u, cur_X, status_str = _run_solver()
    t_sdp = time.perf_counter() - t0
    cur_ub = sdp_ub
    tri_set: set[tuple[int, int, int, int]] = set()
    rlt_set: set[tuple[int, int, str]] = set()

    for _ in range(max_rounds):
        if not math.isfinite(cur_ub):
            break
        added = 0
        for cut in separate_sdp_triangle_cuts(cur_u, cur_X, max_cuts=tri_cuts_per_round, viol_tol=1e-4):
            if cut in tri_set:
                continue
            tri_set.add(cut)
            added += 1
            ct, p, q, rv = cut
            if ct == 10:
                add_ineq([(sidx(1 + p, 1 + q), -1.0 / sq2)], 0.0)
            elif ct == 11:
                add_ineq([(sidx(1 + p, 1 + q), 1.0 / sq2), (sidx(0, 1 + p), -1.0 / sq2)], 0.0)
            elif ct == 12:
                add_ineq([(sidx(1 + p, 1 + q), 1.0 / sq2), (sidx(0, 1 + q), -1.0 / sq2)], 0.0)
            elif ct == 13:
                add_ineq([(sidx(0, 1 + p), 1.0 / sq2), (sidx(0, 1 + q), 1.0 / sq2), (sidx(1 + p, 1 + q), -1.0 / sq2)], 1.0)
            elif ct == 0:
                add_ineq([(sidx(1 + p, 1 + q), 1.0 / sq2), (sidx(1 + p, 1 + rv), 1.0 / sq2), (sidx(1 + q, 1 + rv), -1.0 / sq2), (sidx(0, 1 + p), -1.0 / sq2)], 0.0)
            elif ct == 1:
                add_ineq([(sidx(1 + p, 1 + q), 1.0 / sq2), (sidx(1 + q, 1 + rv), 1.0 / sq2), (sidx(1 + p, 1 + rv), -1.0 / sq2), (sidx(0, 1 + q), -1.0 / sq2)], 0.0)
            elif ct == 2:
                add_ineq([(sidx(1 + p, 1 + rv), 1.0 / sq2), (sidx(1 + q, 1 + rv), 1.0 / sq2), (sidx(1 + p, 1 + q), -1.0 / sq2), (sidx(0, 1 + rv), -1.0 / sq2)], 0.0)
            elif ct == 3:
                add_ineq([(sidx(0, 1 + p), 1.0 / sq2), (sidx(0, 1 + q), 1.0 / sq2), (sidx(0, 1 + rv), 1.0 / sq2), (sidx(1 + p, 1 + q), -1.0 / sq2), (sidx(1 + p, 1 + rv), -1.0 / sq2), (sidx(1 + q, 1 + rv), -1.0 / sq2)], 1.0)

        if A_dw.shape[0] > 0 and rlt_cuts_per_round > 0:
            cands: list[tuple[float, int, int, str]] = []
            for rc in range(A_dw.shape[0]):
                a_v, bv = A_dw[rc], float(b_dw[rc])
                au = a_v @ cur_X
                sa = float(a_v @ cur_u)
                for p in range(n):
                    v1 = float(au[p] - bv * cur_u[p])
                    if v1 > 1e-4 and (rc, p, "u") not in rlt_set:
                        cands.append((v1, rc, p, "u"))
                    v2 = float(sa - au[p] + bv * cur_u[p] - bv)
                    if v2 > 1e-4 and (rc, p, "1mu") not in rlt_set:
                        cands.append((v2, rc, p, "1mu"))
            cands.sort(key=lambda z: -z[0])
            for _, rc, p, kind in cands[:rlt_cuts_per_round]:
                rlt_set.add((rc, p, kind))
                added += 1
                a_v, bv = A_dw[rc], float(b_dw[rc])
                nz = np.nonzero(np.abs(a_v) > 1e-12)[0]
                if kind == "u":
                    ents = [(sidx(1 + int(j), 1 + p), float(a_v[j]) * (1.0 if int(j) == p else 1.0 / sq2)) for j in nz]
                    ents.append((sidx(0, 1 + p), -bv / sq2))
                    add_ineq(ents, 0.0)
                else:
                    ents = []
                    for j in nz:
                        ents.append((sidx(0, 1 + int(j)), float(a_v[j]) / sq2))
                        ents.append((sidx(1 + int(j), 1 + p), -float(a_v[j]) * (1.0 if int(j) == p else 1.0 / sq2)))
                    ents.append((sidx(0, 1 + p), bv / sq2))
                    add_ineq(ents, bv)

        if added == 0:
            break
        nxt_ub, nxt_u, nxt_X, st_r = _run_solver()
        if math.isfinite(nxt_ub):
            cur_ub = min(cur_ub, nxt_ub)
            cur_u, cur_X, status_str = nxt_u, nxt_X, st_r
        else:
            break

    return {
        "sdp_ub": float(sdp_ub),
        "sdp_tri_ub": float(cur_ub),
        "n_tri_cuts": len(tri_set),
        "n_rlt_cuts": len(rlt_set),
        "sdp_time_s": float(t_sdp),
        "sdp_tri_time_s": float(time.perf_counter() - t0),
        "status": status_str,
        "u_sdp": cur_u,
    }


def _solve_dw_sdp_tri_cvxpy(
    inst: MultiTierInstance,
    max_rounds: int,
    tri_cuts_per_round: int,
    rlt_cuts_per_round: int,
    tol: float,
) -> dict[str, Any]:
    import cvxpy as cp

    t0 = time.perf_counter()
    dw = inst.to_dw_qubo(include_monotonicity=False)
    n, d_w = dw["n_dw"], dw["d_w"]
    n_slots = inst.n_slots
    c_min, W_up = dw["c_dw"], dw["W_dw_upper"]
    Q_min = 0.5 * (W_up + W_up.T)
    np.fill_diagonal(Q_min, 0.0)
    const_dw = float(dw["const_dw"])
    A_dw, b_dw = dw["A_dw"], dw["b_dw"]

    def _solve_primal(
        tri_cuts: list[tuple[int, int, int, int]],
        rlt_rows: list[tuple[int, int, str]],
    ) -> tuple[float, np.ndarray, np.ndarray, str]:
        X = cp.Variable((n, n), symmetric=True)
        u = cp.Variable(n)
        Y = cp.bmat([[np.ones((1, 1)), cp.reshape(u, (1, n), order="C")], [cp.reshape(u, (n, 1), order="C"), X]])
        cons = [Y >> 0, cp.diag(X) == u, u >= 0, u <= 1]
        if d_w >= 2:
            mr, mc, mv, m_rid = [], [], [], 0
            eq_p, eq_q, eq_s = [], [], []
            for s in range(n_slots):
                base = s * d_w
                for r in range(d_w - 1):
                    mr.extend([m_rid, m_rid]); mc.extend([base + r + 1, base + r]); mv.extend([1.0, -1.0]); m_rid += 1
                for r in range(d_w):
                    for s_r in range(r + 1, d_w):
                        eq_p.append(base + r); eq_q.append(base + s_r); eq_s.append(base + s_r)
            cons.append(sparse.csc_matrix((mv, (mr, mc)), shape=(m_rid, n)) @ u <= 0.0)
            cons.append(X[eq_p, eq_q] == u[eq_s])
        if A_dw.shape[0] > 0:
            cons.append(A_dw @ u <= b_dw)

        if tri_cuts or rlt_rows:
            y_vec = cp.hstack([u, cp.vec(X, order="C")])
            cr, cc, cv, crhs, rid = [], [], [], [], 0
            for ct, p, q, r in tri_cuts:
                if ct == 10:
                    cr.append(rid); cc.append(n + p * n + q); cv.append(-1.0); crhs.append(0.0)
                elif ct == 11:
                    cr.extend([rid, rid]); cc.extend([n + p * n + q, p]); cv.extend([1.0, -1.0]); crhs.append(0.0)
                elif ct == 12:
                    cr.extend([rid, rid]); cc.extend([n + p * n + q, q]); cv.extend([1.0, -1.0]); crhs.append(0.0)
                elif ct == 13:
                    cr.extend([rid, rid, rid]); cc.extend([p, q, n + p * n + q]); cv.extend([1.0, 1.0, -1.0]); crhs.append(1.0)
                elif ct == 0:
                    cr.extend([rid] * 4); cc.extend([n + p * n + q, n + p * n + r, n + q * n + r, p]); cv.extend([1.0, 1.0, -1.0, -1.0]); crhs.append(0.0)
                elif ct == 1:
                    cr.extend([rid] * 4); cc.extend([n + p * n + q, n + q * n + r, n + p * n + r, q]); cv.extend([1.0, 1.0, -1.0, -1.0]); crhs.append(0.0)
                elif ct == 2:
                    cr.extend([rid] * 4); cc.extend([n + p * n + r, n + q * n + r, n + p * n + q, r]); cv.extend([1.0, 1.0, -1.0, -1.0]); crhs.append(0.0)
                elif ct == 3:
                    cr.extend([rid] * 6); cc.extend([p, q, r, n + p * n + q, n + p * n + r, n + q * n + r]); cv.extend([1.0, 1.0, 1.0, -1.0, -1.0, -1.0]); crhs.append(1.0)
                rid += 1
            for rc, p, kind in rlt_rows:
                a_v, bv = A_dw[rc], float(b_dw[rc])
                nz = np.nonzero(np.abs(a_v) > 1e-12)[0]
                if kind == "u":
                    for j in nz:
                        cr.append(rid); cc.append(n + int(j) * n + p); cv.append(float(a_v[j]))
                    cr.append(rid); cc.append(p); cv.append(-bv); crhs.append(0.0)
                else:
                    for j in nz:
                        cr.append(rid); cc.append(int(j)); cv.append(float(a_v[j]))
                        cr.append(rid); cc.append(n + int(j) * n + p); cv.append(-float(a_v[j]))
                    cr.append(rid); cc.append(p); cv.append(bv); crhs.append(bv)
                rid += 1
            cons.append(sparse.csc_matrix((cv, (cr, cc)), shape=(rid, n + n * n)) @ y_vec <= np.asarray(crhs))

        prob = cp.Problem(cp.Minimize(c_min @ u + cp.sum(cp.multiply(Q_min, X))), cons)
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol)
        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or u.value is None or X.value is None:
            return float("nan"), np.zeros(n), np.zeros((n, n)), str(prob.status)
        return float(-(const_dw + prob.value)), np.asarray(u.value, dtype=np.float64), np.asarray(X.value, dtype=np.float64), str(prob.status)

    sdp_ub, cur_u, cur_X, st = _solve_primal([], [])
    t_sdp = time.perf_counter() - t0
    cur_ub = sdp_ub
    tri_list: list[tuple[int, int, int, int]] = []
    tri_set: set[tuple[int, int, int, int]] = set()
    rlt_list: list[tuple[int, int, str]] = []
    rlt_set: set[tuple[int, int, str]] = set()

    for _ in range(max_rounds):
        if not math.isfinite(cur_ub):
            break
        added = 0
        for cut in separate_sdp_triangle_cuts(cur_u, cur_X, max_cuts=tri_cuts_per_round, viol_tol=1e-4):
            if cut not in tri_set:
                tri_set.add(cut); tri_list.append(cut); added += 1
        if A_dw.shape[0] > 0 and rlt_cuts_per_round > 0:
            cands: list[tuple[float, int, int, str]] = []
            AX, Au = A_dw @ cur_X, A_dw @ cur_u
            for rc in range(A_dw.shape[0]):
                bv = float(b_dw[rc])
                for p in range(n):
                    v1 = float(AX[rc, p] - bv * cur_u[p])
                    if v1 > 1e-4 and (rc, p, "u") not in rlt_set:
                        cands.append((v1, rc, p, "u"))
                    v2 = float((Au[rc] - AX[rc, p]) - bv * (1.0 - cur_u[p]))
                    if v2 > 1e-4 and (rc, p, "1mu") not in rlt_set:
                        cands.append((v2, rc, p, "1mu"))
            cands.sort(key=lambda z: -z[0])
            for _, rc, p, kind in cands[:rlt_cuts_per_round]:
                rlt_set.add((rc, p, kind)); rlt_list.append((rc, p, kind)); added += 1
        if added == 0:
            break
        nxt_ub, nxt_u, nxt_X, st_r = _solve_primal(tri_list, rlt_list)
        if math.isfinite(nxt_ub):
            cur_ub = min(cur_ub, nxt_ub)
            cur_u, cur_X, st = nxt_u, nxt_X, st_r

    return {
        "sdp_ub": float(sdp_ub),
        "sdp_tri_ub": float(cur_ub),
        "n_tri_cuts": len(tri_list),
        "n_rlt_cuts": len(rlt_list),
        "sdp_time_s": float(t_sdp),
        "sdp_tri_time_s": float(time.perf_counter() - t0),
        "status": st,
        "u_sdp": cur_u,
    }


def qcr_diagonal_shift_sdp(
    c_lin: np.ndarray,
    Q_upper: np.ndarray,
    sense: str = "min",
    constraints_A: np.ndarray | None = None,
    constraints_b: np.ndarray | None = None,
    constraints_sense: Sequence[str] | None = None,
    eps_psd: float = 1e-7,
) -> dict[str, Any]:
    """Compute dual-valid QCR diagonal shift u* via Clarabel Shor SDP so that
    Q_c = Q_min + diag(u*) >> 0 (lambda_min >= eps_psd) [Sec. 4.3; Online Supplement S3].
    """
    import cvxpy as cp

    t0 = time.perf_counter()
    c = np.asarray(c_lin, dtype=np.float64).copy()
    Q = np.asarray(Q_upper, dtype=np.float64).copy()
    n = c.shape[0]
    if Q.shape != (n, n):
        raise ValueError(f"Q_upper shape {Q.shape} does not match n={n}.")

    c = c + np.diag(Q)
    Q_off = Q.copy()
    np.fill_diagonal(Q_off, 0.0)
    Q_sym = 0.5 * (Q_off + Q_off.T)

    sign = 1.0 if sense == "min" else -1.0
    c_min, Q_min = sign * c, sign * Q_sym

    X = cp.Variable((n, n), symmetric=True)
    x = cp.Variable(n)
    M_mat = cp.bmat([[np.ones((1, 1)), cp.reshape(x, (1, n), order="C")], [cp.reshape(x, (n, 1), order="C"), X]])
    diag_eq = cp.diag(X) == x
    cons = [M_mat >> 0, diag_eq, x >= 0, x <= 1]

    if constraints_A is not None and constraints_b is not None:
        A_arr = np.asarray(constraints_A, dtype=np.float64)
        b_arr = np.asarray(constraints_b, dtype=np.float64)
        senses = constraints_sense or ["<="] * A_arr.shape[0]
        for row_idx, s_val in enumerate(senses):
            expr = A_arr[row_idx] @ x
            rhs = float(b_arr[row_idx])
            if s_val in ("<=", "le"):
                cons.append(expr <= rhs)
            elif s_val in (">=", "ge"):
                cons.append(expr >= rhs)
            elif s_val in ("==", "eq"):
                cons.append(expr == rhs)
            else:
                raise ValueError(f"Unsupported constraint sense: {s_val!r}")

    prob = cp.Problem(cp.Minimize(c_min @ x + cp.sum(cp.multiply(Q_min, X))), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-8)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or x.value is None:
        raise RuntimeError(f"Clarabel SDP failed with status {prob.status!r}.")

    u_dual = np.asarray(diag_eq.dual_value, dtype=np.float64).reshape(n)
    eig_pos = float(np.min(np.linalg.eigvalsh(Q_min + np.diag(u_dual))))
    eig_neg = float(np.min(np.linalg.eigvalsh(Q_min - np.diag(u_dual))))
    u_shift = u_dual if eig_pos >= eig_neg else -u_dual

    min_eig = float(np.min(np.linalg.eigvalsh(Q_min + np.diag(u_shift))))
    if min_eig < eps_psd:
        u_shift = u_shift + (eps_psd - min_eig)

    Q_convex = Q_min + np.diag(u_shift)
    return {
        "status": str(prob.status),
        "sense": sense,
        "sdp_bound": float(sign * prob.value),
        "u_shift": u_shift,
        "c_shifted_min": c_min - u_shift,
        "Q_convex_min": Q_convex,
        "min_eig_Q_convex": float(np.min(np.linalg.eigvalsh(Q_convex))),
        "x_sdp": np.asarray(x.value, dtype=np.float64),
        "solve_time_s": float(time.perf_counter() - t0),
    }


def _bin_violation(x: np.ndarray, A_ub: np.ndarray, b_ub: np.ndarray, A_eq: np.ndarray, b_eq: np.ndarray) -> float:
    viol = 0.0
    if len(b_ub) > 0:
        viol += float(np.sum(np.maximum(0.0, A_ub @ x - b_ub)))
    if len(b_eq) > 0:
        viol += float(np.sum(np.abs(A_eq @ x - b_eq)))
    return viol


def _repair_sign_sensitive(
    x_init: np.ndarray,
    c_min: np.ndarray,
    W_min: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    max_steps: int = 200,
) -> np.ndarray | None:
    """Sign-sensitive greedy feasibility repair + feasible 1-flip polish [Online Supplement S3]."""
    x = np.clip(np.round(np.asarray(x_init, dtype=np.float64)), 0.0, 1.0)
    n = len(x)
    W_sym = W_min + W_min.T

    def delta_e(xc: np.ndarray, idx: int) -> float:
        return float((1.0 - 2.0 * xc[idx]) * (c_min[idx] + float(np.dot(W_sym[idx], xc))))

    for _ in range(max_steps):
        cur_v = _bin_violation(x, A_ub, b_ub, A_eq, b_eq)
        if cur_v <= 1e-7:
            break
        best_i, best_key = -1, (cur_v - 1e-12, float("inf"))
        for i in range(n):
            de = delta_e(x, i)
            x[i] = 1.0 - x[i]
            v_new = _bin_violation(x, A_ub, b_ub, A_eq, b_eq)
            x[i] = 1.0 - x[i]
            if v_new < best_key[0] - 1e-12 or (abs(v_new - best_key[0]) <= 1e-12 and de < best_key[1]):
                best_key = (v_new, de)
                best_i = i
        if best_i < 0:
            break
        x[best_i] = 1.0 - x[best_i]

    if _bin_violation(x, A_ub, b_ub, A_eq, b_eq) > 1e-7:
        return None

    for _ in range(min(max_steps, 4 * n)):
        best_i, best_de = -1, -1e-12
        for i in range(n):
            de = delta_e(x, i)
            if de < best_de:
                x[i] = 1.0 - x[i]
                ok = _bin_violation(x, A_ub, b_ub, A_eq, b_eq) <= 1e-7
                x[i] = 1.0 - x[i]
                if ok:
                    best_de, best_i = de, i
        if best_i < 0:
            break
        x[best_i] = 1.0 - x[best_i]
    return x


def solve_qcr_eigen_oa(
    c: np.ndarray,
    W_upper: np.ndarray,
    const: float = 0.0,
    sense: str = "min",
    A_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    A_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    time_limit: float = 30.0,
    n_rr_draws: int = 50,
    run_eigen_oa: bool = True,
    max_oa_iter: int = 25,
    max_eigen_modes: int | None = None,
    eig_tol: float = 1e-10,
    tol: float = 1e-6,
    seed: int = 0,
) -> dict[str, Any]:
    """Dual-valid QCR pipeline combining SDP+RR (rounded x0 + Bernoulli rounding +
    sign-sensitive repair) and Eigen-OA spectral disaggregation eta_r >= (v_r^T x)^2
    via single-threaded HiGHS [Sec. 4.3; Online Supplement S3].
    """
    t0 = time.perf_counter()
    c_in = np.asarray(c, dtype=np.float64).copy()
    W_in = np.triu(np.asarray(W_upper, dtype=np.float64), k=1)
    n = c_in.shape[0]
    sign = 1.0 if sense == "min" else -1.0
    c_min, W_min, const_min = sign * c_in, sign * W_in, sign * float(const)

    A_u = np.zeros((0, n), dtype=np.float64) if A_ub is None else np.asarray(A_ub, dtype=np.float64)
    b_u = np.zeros(0, dtype=np.float64) if b_ub is None else np.asarray(b_ub, dtype=np.float64)
    A_e = np.zeros((0, n), dtype=np.float64) if A_eq is None else np.asarray(A_eq, dtype=np.float64)
    b_e = np.zeros(0, dtype=np.float64) if b_eq is None else np.asarray(b_eq, dtype=np.float64)

    rows_all = [A_u[i] for i in range(len(b_u))] + [A_e[i] for i in range(len(b_e))]
    bs_all = list(b_u) + list(b_e)
    senses_all = ["<="] * len(b_u) + ["=="] * len(b_e)

    sdp = qcr_diagonal_shift_sdp(
        c_min,
        W_min,
        sense="min",
        constraints_A=np.asarray(rows_all, dtype=np.float64) if rows_all else None,
        constraints_b=np.asarray(bs_all, dtype=np.float64) if bs_all else None,
        constraints_sense=senses_all if rows_all else None,
    )
    t_sdp = time.perf_counter() - t0
    Qc = sdp["Q_convex_min"]
    csh = sdp["c_shifted_min"]
    x_sdp = np.clip(sdp["x_sdp"], 0.0, 1.0)
    lb_sdp = float(sdp["sdp_bound"]) + const_min

    best_x: np.ndarray | None = None
    best_e = float("inf")

    def eval_e(xv: np.ndarray) -> float:
        return float(const_min + np.dot(c_min, xv) + float(xv @ W_min @ xv))

    def record(xc: np.ndarray | None) -> None:
        nonlocal best_x, best_e
        if xc is None or _bin_violation(xc, A_u, b_u, A_e, b_e) > 1e-7:
            return
        e_val = eval_e(xc)
        if e_val < best_e - 1e-12:
            best_e = e_val
            best_x = xc.copy()

    x0 = np.clip(np.round(x_sdp), 0.0, 1.0)
    record(x0)
    record(_repair_sign_sensitive(x0, c_min, W_min, A_u, b_u, A_e, b_e))

    rng = np.random.default_rng(deterministic_seed(202602, int(seed), n))
    rr_pts: list[np.ndarray] = [best_x.copy()] if best_x is not None else []
    for draw_idx in range(int(n_rr_draws)):
        if (time.perf_counter() - t0) >= time_limit - 0.05:
            break
        if draw_idx == 0:
            x_raw = (x_sdp >= 0.5).astype(np.float64)
        elif draw_idx < 5:
            x_raw = (x_sdp >= (0.25 + 0.15 * draw_idx)).astype(np.float64)
        else:
            x_raw = (rng.random(n) < x_sdp).astype(np.float64)
        x_rep = _repair_sign_sensitive(x_raw, c_min, W_min, A_u, b_u, A_e, b_e)
        if x_rep is not None:
            record(x_rep)
            if len(rr_pts) < 4 and all(not np.array_equal(x_rep, p) for p in rr_pts):
                rr_pts.append(x_rep.copy())

    t_rr = time.perf_counter() - t0
    rr_best_e = float(best_e)
    dual_lb = float(lb_sdp)
    proven = best_x is not None and (best_e - dual_lb) <= tol * max(1.0, abs(best_e))

    n_iter = 0
    oa_iter1_lb: float | None = None
    if run_eigen_oa and not proven:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (Qc + Qc.T))
        mask = eigvals > eig_tol
        order = np.argsort(eigvals[mask])[::-1]
        eigvals = eigvals[mask][order]
        eigvecs = eigvecs[:, mask][:, order]

        Q_tail: np.ndarray | None = None
        if max_eigen_modes is not None and len(eigvals) > int(max_eigen_modes):
            k_keep = int(max_eigen_modes)
            Q_tail = (eigvecs[:, k_keep:] * eigvals[k_keep:]) @ eigvecs[:, k_keep:].T
            eigvals, eigvecs = eigvals[:k_keep], eigvecs[:, :k_keep]

        n_modes = len(eigvals)
        n_epi = n_modes + (1 if Q_tail is not None else 0)
        n_vars = n + n_epi
        obj = np.zeros(n_vars, dtype=np.float64)
        obj[:n] = csh
        obj[n : n + n_modes] = eigvals
        if Q_tail is not None:
            obj[n + n_modes] = 1.0

        integ = np.zeros(n_vars, dtype=np.int64)
        integ[:n] = 1
        clb = np.zeros(n_vars, dtype=np.float64)
        cub = np.concatenate([np.ones(n, dtype=np.float64), np.full(n_epi, highspy.kHighsInf, dtype=np.float64)])

        base_rows: list[np.ndarray] = []
        base_lb: list[float] = []
        base_ub: list[float] = []
        for i_r in range(len(b_u)):
            row = np.zeros(n_vars, dtype=np.float64)
            row[:n] = A_u[i_r]
            base_rows.append(row); base_lb.append(-np.inf); base_ub.append(float(b_u[i_r]))
        for i_r in range(len(b_e)):
            row = np.zeros(n_vars, dtype=np.float64)
            row[:n] = A_e[i_r]
            base_rows.append(row); base_lb.append(float(b_e[i_r])); base_ub.append(float(b_e[i_r]))

        # Valid global SDP lower-bound floor cut.
        base_rows.append(obj.copy())
        base_lb.append(float(lb_sdp - const_min - 1e-7))
        base_ub.append(np.inf)

        def add_cuts(x_ref: np.ndarray) -> None:
            proj = eigvecs.T @ x_ref
            for r_idx in range(n_modes):
                s_r = float(proj[r_idx])
                if abs(s_r) <= 1e-12:
                    continue
                row = np.zeros(n_vars, dtype=np.float64)
                row[:n] = -2.0 * s_r * eigvecs[:, r_idx]
                row[n + r_idx] = 1.0
                base_rows.append(row); base_lb.append(-s_r * s_r); base_ub.append(np.inf)
            if Q_tail is not None:
                row_t = np.zeros(n_vars, dtype=np.float64)
                row_t[:n] = -2.0 * (Q_tail @ x_ref)
                row_t[n + n_modes] = 1.0
                base_rows.append(row_t); base_lb.append(-float(x_ref @ Q_tail @ x_ref)); base_ub.append(np.inf)

        add_cuts(x_sdp)
        add_cuts(x0)
        for pt in rr_pts[:2]:
            if not np.array_equal(pt, x0):
                add_cuts(pt)

        while n_iter < int(max_oa_iter):
            rem = time_limit - (time.perf_counter() - t0)
            if rem <= 0.05:
                break
            A_oa = sparse.csc_matrix(np.asarray(base_rows, dtype=np.float64))
            res = solve_highs_lp_milp(obj, A_oa, np.asarray(base_lb), np.asarray(base_ub), clb, cub, integrality=integ, time_limit=rem)
            n_iter += 1
            if res["x"] is None:
                break
            x_it = np.clip(np.round(res["x"][:n]), 0.0, 1.0)
            record(x_it)
            if res["optimal"]:
                m_lb = float(res["obj_val"]) + const_min
                dual_lb = max(dual_lb, m_lb)
                if n_iter == 1:
                    oa_iter1_lb = m_lb
                if (best_e - dual_lb) <= tol * max(1.0, abs(best_e)):
                    proven = True
                    break
                add_cuts(x_it)
            else:
                break

    sdp_tol = 1e-5 * (1.0 + abs(lb_sdp))
    return {
        "sense": sense,
        "sdp_bound_energy": float(lb_sdp),
        "sdp_bound_profit": float(-lb_sdp),
        "t_sdp": float(t_sdp),
        "t_rr": float(t_rr),
        "rr_best_energy": rr_best_e,
        "rr_best_profit": float(-rr_best_e) if math.isfinite(rr_best_e) else None,
        "best_x": best_x,
        "best_energy": float(best_e),
        "best_profit": float(-best_e) if math.isfinite(best_e) else None,
        "dual_bound_energy": float(dual_lb),
        "dual_bound_profit": float(-dual_lb),
        "oa_iter1_dual_bound_energy": oa_iter1_lb,
        "oa_broke_sdp_at_iter1": bool(oa_iter1_lb is not None and oa_iter1_lb > lb_sdp + 1e-6),
        "proven_optimal": bool(proven),
        "sdp_bound_violated": bool(best_x is not None and best_e < lb_sdp - sdp_tol),
        "n_iter": n_iter,
        "min_eig_Qc": float(sdp["min_eig_Q_convex"]),
        "total_wall_s": float(time.perf_counter() - t0),
    }
