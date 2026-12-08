"""Domain-Wall encoding, slack-free separable constraint lifting, and weighted L1
menu-cost submodularity for multi-level, multi-period retail pricing (Sec. 3.1,
Sec. 3.4, Sec. 5.1-5.2; Prop. 1, Thm. 3, Prop. 2; Online Supplement S2).

Conventions:
  - Discrete price tiers k_{i,t} in {0, ..., K-1} along a strictly decreasing ladder
    p_{i,0} > p_{i,1} > ... > p_{i,K-1} > 0, with step widths Delta^p_{i,r} = p_{i,r-1} - p_{i,r} > 0.
  - Domain-Wall (DW) coordinates u_{i,t,r} = 1[k_{i,t} >= r] (r = 1, ..., K-1) satisfy
    1 >= u_{i,t,1} >= ... >= u_{i,t,K-1} >= 0 and z_{i,t} = e_0 + A_K u_{i,t} [Eq. (2)].
  - Profit maximization F(x) / Pi(z) maps to binary minimization energy E_0 = -F = -Pi
    with strictly upper-triangular quadratic matrix W_upper (W_{ij} < 0 submodular).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class LinearConstraint:
    """Linear constraint a^T x {<=, >=, ==} rhs on binary variables x in {0, 1}^n."""

    name: str
    coeffs: np.ndarray
    rhs: float
    sense: str = "le"

    def __post_init__(self) -> None:
        self.coeffs = np.asarray(self.coeffs, dtype=np.float64).copy()
        self.rhs = float(self.rhs)
        if self.sense not in ("le", "ge", "eq"):
            raise ValueError(f"Unsupported constraint sense: {self.sense!r}")

    def violation(self, x: np.ndarray) -> float:
        val = float(np.dot(self.coeffs, np.asarray(x, dtype=np.float64)))
        if self.sense == "le":
            return max(0.0, val - self.rhs)
        if self.sense == "ge":
            return max(0.0, self.rhs - val)
        return abs(val - self.rhs)

    def as_le_rows(self) -> list[tuple[np.ndarray, float]]:
        if self.sense == "le":
            return [(self.coeffs.copy(), self.rhs)]
        if self.sense == "ge":
            return [(-self.coeffs.copy(), -self.rhs)]
        return [(self.coeffs.copy(), self.rhs), (-self.coeffs.copy(), -self.rhs)]


@dataclass
class ConstrainedBQP:
    """Binary promotion-selection BQP (Sec. 3.1):
        max_{x in {0,1}^n} F(x) = const_offset + r^T x + sum_{i < j} Q_{ij} x_i x_j
        subject to linear constraints A x <= b.

    In minimization form E_0(x) = -F(x) = -const_offset + c^T x + sum_{i < j} W_{ij} x_i x_j,
    where c = -r and W = -Q_upper (Q_{ij} > 0 halo => W_{ij} < 0 submodular; Remark 1).
    """

    r: np.ndarray
    Q_upper: np.ndarray
    constraints: list[LinearConstraint]
    const_offset: float = 0.0

    def __post_init__(self) -> None:
        self.r = np.asarray(self.r, dtype=np.float64).copy()
        self.Q_upper = np.triu(np.asarray(self.Q_upper, dtype=np.float64), k=1).copy()
        self.n = int(len(self.r))
        if self.Q_upper.shape != (self.n, self.n):
            raise ValueError(f"Q_upper shape {self.Q_upper.shape} does not match n={self.n}.")

    @property
    def c_min(self) -> np.ndarray:
        return -self.r

    @property
    def W_min_upper(self) -> np.ndarray:
        return -self.Q_upper

    def eval_profit(self, x: np.ndarray) -> float:
        xf = np.asarray(x, dtype=np.float64)
        return float(self.const_offset + np.dot(self.r, xf) + float(xf @ self.Q_upper @ xf))

    def eval_energy(self, x: np.ndarray) -> float:
        return -self.eval_profit(x)

    def is_feasible(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        return all(con.violation(x) <= tol for con in self.constraints)

    def standard_le_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        rows_a: list[np.ndarray] = []
        rows_b: list[float] = []
        for con in self.constraints:
            for a_row, b_val in con.as_le_rows():
                rows_a.append(a_row)
                rows_b.append(b_val)
        if not rows_a:
            return np.zeros((0, self.n), dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.vstack(rows_a), np.asarray(rows_b, dtype=np.float64)


def exact_bruteforce_bqp(bqp: ConstrainedBQP, tol: float = 1e-9) -> dict[str, Any]:
    """Exact enumeration over {0, 1}^n returning all tied global optima F* (for n <= 20)."""
    if bqp.n > 20:
        raise ValueError(f"n={bqp.n} exceeds brute-force limit 20.")
    n_states = 1 << bqp.n
    bits = ((np.arange(n_states, dtype=np.int64)[:, None] >> np.arange(bqp.n)) & 1).astype(np.int64)
    A_le, b_le = bqp.standard_le_matrix()
    if A_le.shape[0] > 0:
        feas_mask = np.all(bits @ A_le.T <= b_le[None, :] + tol, axis=1)
    else:
        feas_mask = np.ones(n_states, dtype=bool)
    feas_bits = bits[feas_mask]
    if len(feas_bits) == 0:
        raise ValueError("ConstrainedBQP has an empty feasible set.")

    xf = feas_bits.astype(np.float64)
    profits = bqp.const_offset + xf @ bqp.r + np.sum((xf @ bqp.Q_upper) * xf, axis=1)
    best_idx = int(np.argmax(profits))
    f_star = float(profits[best_idx])
    opt_states = feas_bits[profits >= f_star - tol]
    return {
        "F_star": f_star,
        "E_star": -f_star,
        "x_star": feas_bits[best_idx].copy(),
        "opt_states": opt_states,
        "n_feasible": int(len(feas_bits)),
    }


def dw_transform_matrix(K: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (e_0, A_K) for the Domain-Wall bijection z = e_0 + A_K u [Eq. (2)]."""
    if K < 2:
        raise ValueError("Number of price tiers K must be at least 2.")
    e0 = np.zeros(K, dtype=np.float64)
    e0[0] = 1.0
    A_K = np.zeros((K, K - 1), dtype=np.float64)
    for r in range(K - 1):
        A_K[r, r] = -1.0
        A_K[r + 1, r] = 1.0
    return e0, A_K


def dw_encode_tiers(k_vec: Sequence[int] | np.ndarray, K: int) -> np.ndarray:
    """Encode tier indices k in {0, ..., K-1}^S into Domain-Wall bits u in {0, 1}^{S*(K-1)}."""
    k_arr = np.asarray(k_vec, dtype=np.int64).ravel()
    if np.any((k_arr < 0) | (k_arr >= K)):
        raise ValueError(f"Tier indices must lie in [0, {K - 1}].")
    d_w = K - 1
    thresholds = np.arange(1, K, dtype=np.int64)[None, :]
    return (k_arr[:, None] >= thresholds).astype(np.int64).ravel()


def dw_decode_tiers(u: Sequence[int] | np.ndarray, K: int) -> np.ndarray | None:
    """Decode Domain-Wall vector u into tiers k; returns None if any chain violates monotonicity."""
    u_arr = np.asarray(u, dtype=np.int64).ravel()
    d_w = K - 1
    if u_arr.size % d_w != 0:
        raise ValueError(f"DW vector length {u_arr.size} is not divisible by K-1={d_w}.")
    U = u_arr.reshape(-1, d_w)
    if d_w >= 2 and np.any(U[:, 1:] > U[:, :-1]):
        return None
    return np.sum(U, axis=1).astype(np.int64)


def dw_chain_violations(u: Sequence[int] | np.ndarray, K: int) -> float:
    """Evaluate unit chain-violation count P_DW(u) = sum_{s,r} (u_{s,r+1} - u_{s,r} u_{s,r+1}) [Sec. 3.1]."""
    d_w = K - 1
    if d_w < 2:
        return 0.0
    U = np.asarray(u, dtype=np.float64).reshape(-1, d_w)
    return float(np.sum(U[:, 1:] - U[:, :-1] * U[:, 1:]))


@dataclass
class DWConstraint:
    """Separable multi-level constraint sum_s g_s(k_s) {<=, >=, ==} rhs lifted without slacks
    into Domain-Wall coordinates via Abel summation [Prop. 1; Online Supplement Eq. (S5)]:
        g_s(k_s) = g_s(0) + sum_{r=1}^{K-1} (g_s(r) - g_s(r-1)) u_{s,r}.
    """

    name: str
    tier_table: np.ndarray
    rhs: float
    sense: str = "le"

    def __post_init__(self) -> None:
        self.tier_table = np.asarray(self.tier_table, dtype=np.float64).copy()
        if self.tier_table.ndim != 2 or self.tier_table.shape[1] < 2:
            raise ValueError("tier_table must have shape (n_slots, K) with K >= 2.")
        if self.sense not in ("le", "ge", "eq"):
            raise ValueError(f"Unsupported constraint sense: {self.sense!r}")
        self.n_slots, self.K = self.tier_table.shape
        self.rhs = float(self.rhs)
        self.base_const = float(np.sum(self.tier_table[:, 0]))
        self.coeffs_dw = np.diff(self.tier_table, axis=1).reshape(-1).copy()
        self.rhs_dw = float(self.rhs - self.base_const)

    def as_le_rows_dw(self) -> list[tuple[np.ndarray, float]]:
        if self.sense == "le":
            return [(self.coeffs_dw.copy(), self.rhs_dw)]
        if self.sense == "ge":
            return [(-self.coeffs_dw.copy(), -self.rhs_dw)]
        return [(self.coeffs_dw.copy(), self.rhs_dw), (-self.coeffs_dw.copy(), -self.rhs_dw)]


def lift_dw_constraints(
    constraints: Sequence[DWConstraint],
    n_slots: int,
    K: int,
    include_monotonicity: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble slack-free A_le u <= b_le in DW coordinates [Prop. 1]."""
    d_w = K - 1
    n_vars = n_slots * d_w
    rows_a: list[np.ndarray] = []
    rows_b: list[float] = []
    for con in constraints:
        for a_row, b_val in con.as_le_rows_dw():
            rows_a.append(a_row)
            rows_b.append(b_val)
    if include_monotonicity and d_w >= 2:
        for s in range(n_slots):
            base = s * d_w
            for r in range(d_w - 1):
                row = np.zeros(n_vars, dtype=np.float64)
                row[base + r] = -1.0
                row[base + r + 1] = 1.0
                rows_a.append(row)
                rows_b.append(0.0)
    if not rows_a:
        return np.zeros((0, n_vars), dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.vstack(rows_a), np.asarray(rows_b, dtype=np.float64)


def weighted_l1_menu_terms(
    price_ladder: Sequence[float] | np.ndarray,
    lam_menu: float,
    nbb_linearize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact DW representation of +lam_menu * |p_a - p_b| in minimization energy E_0 = -Pi.

    Returns (lin_vec, block_mat) such that for valid DW vectors u_a, u_b:
        lam_menu * |p_a - p_b| = lin_vec^T (u_a + u_b) + u_a^T block_mat u_b.
    By Theorem 3 [Eq. (5); Supp. Eqs. (S9)-(S10)], block_mat = -2 lam_menu diag(Delta^p) <= 0
    is strictly diagonal and 100% submodular for any strictly decreasing price ladder.
    Under no-back-to-back bans (nbb_linearize=True), Proposition 2(b) [Eq. (6)] sets
    u_{i,t-1,r} u_{i,t,r} = 0 on F_nbb, giving block_mat = 0 with zero distortion on F_nbb.
    """
    p = np.asarray(price_ladder, dtype=np.float64)
    deltas = p[:-1] - p[1:]
    if np.any(deltas <= 0.0):
        raise ValueError("price_ladder must be strictly decreasing: p_0 > p_1 > ... > p_{K-1}.")
    lin = float(lam_menu) * deltas
    if nbb_linearize:
        block = np.zeros((len(deltas), len(deltas)), dtype=np.float64)
    else:
        block = np.diag(-2.0 * float(lam_menu) * deltas)
    return lin, block


def add_dw_chain_penalty(
    c_obj: np.ndarray,
    W_obj: np.ndarray,
    n_slots: int,
    K: int,
    C_dw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (c, W_upper) with submodular chain penalty C_dw * P_DW(u) added [Sec. 3.1, Prop. 1]."""
    c = np.asarray(c_obj, dtype=np.float64).copy()
    W = np.triu(np.asarray(W_obj, dtype=np.float64), k=1).copy()
    d_w = K - 1
    if C_dw > 0.0 and d_w >= 2:
        for s in range(n_slots):
            base = s * d_w
            for r in range(d_w - 1):
                c[base + r + 1] += C_dw
                W[base + r, base + r + 1] -= C_dw
    return c, W


def dw_chain_penalty_threshold(
    c_obj: np.ndarray,
    W_obj: np.ndarray,
    A_le: np.ndarray,
    lam: np.ndarray,
    K: int,
    safety: float = 1.05,
) -> float:
    """Analytical chain-penalty threshold C_dw(lam) preventing invalid integer DW chains from
    attaining lower Lagrangian energy than U_DW [Prop. 1; Online Supplement Eq. (S8)].
    """
    d_w = K - 1
    if d_w < 2:
        return 0.0
    c_arr = np.asarray(c_obj, dtype=np.float64)
    W_arr = np.triu(np.asarray(W_obj, dtype=np.float64), k=1)
    lam_arr = np.maximum(0.0, np.asarray(lam, dtype=np.float64))
    c_lam = c_arr + (A_le.T @ lam_arr if A_le.shape[0] > 0 else 0.0)
    row_abs_w = np.sum(np.abs(W_arr + W_arr.T), axis=1)
    # Max Hamming distance from a 1-break chain to U_DW is floor((K - 1) / 2) [Supp. Eq. (S8)].
    hamming_factor = float(d_w // 2)
    return float(safety * hamming_factor * np.max(np.abs(c_lam) + row_abs_w))


def encode_dw_qubo(
    pi: np.ndarray,
    pair_kernels: dict[tuple[int, int], np.ndarray],
    price_ladders: np.ndarray | None = None,
    lam_menu: float = 0.0,
    n_periods: int = 1,
    nbb_linearize: bool = False,
    C_dw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode multi-level, multi-period pricing objective E_0 = -Pi into DW QUBO (c, W_upper, const)
    using z_s = e_0 + A_K u_s [Eqs. (1)-(2), Thm. 3, Prop. 2(b)].

    Slots are indexed s = t * M + i for t in 0..T-1, i in 0..M-1, where pi has shape (S, K)
    and pair_kernels maps (s1, s2) with s1 < s2 to profit interaction blocks P_{s1,s2} of shape (K, K).
    """
    pi_arr = np.asarray(pi, dtype=np.float64)
    n_slots, K = pi_arr.shape
    d_w = K - 1
    n_vars = n_slots * d_w
    e0, A_K = dw_transform_matrix(K)

    ell = -pi_arr
    c_obj = np.zeros(n_vars, dtype=np.float64)
    W_obj = np.zeros((n_vars, n_vars), dtype=np.float64)
    const_obj = float(np.sum(ell[:, 0]))

    for s in range(n_slots):
        base = s * d_w
        c_obj[base : base + d_w] += A_K.T @ ell[s]

    for (s1, s2), P_blk in pair_kernels.items():
        if s1 >= s2:
            raise ValueError(f"Expected strictly ordered pair (s1 < s2), got ({s1}, {s2}).")
        U_blk = -np.asarray(P_blk, dtype=np.float64)
        const_obj += float(U_blk[0, 0])
        b1, b2 = s1 * d_w, s2 * d_w
        c_obj[b1 : b1 + d_w] += A_K.T @ (U_blk @ e0)
        c_obj[b2 : b2 + d_w] += A_K.T @ (U_blk.T @ e0)
        W_obj[b1 : b1 + d_w, b2 : b2 + d_w] += A_K.T @ U_blk @ A_K

    if n_periods > 1 and lam_menu > 0.0:
        if price_ladders is None:
            raise ValueError("price_ladders is required when n_periods > 1 and lam_menu > 0.")
        M = n_slots // n_periods
        ladders = np.asarray(price_ladders, dtype=np.float64)
        if ladders.ndim == 1:
            ladders = np.broadcast_to(ladders[None, :], (M, K))
        for i in range(M):
            lin_m, blk_m = weighted_l1_menu_terms(ladders[i], lam_menu, nbb_linearize=nbb_linearize)
            for t in range(1, n_periods):
                b1 = ((t - 1) * M + i) * d_w
                b2 = (t * M + i) * d_w
                c_obj[b1 : b1 + d_w] += lin_m
                c_obj[b2 : b2 + d_w] += lin_m
                W_obj[b1 : b1 + d_w, b2 : b2 + d_w] += blk_m

    if C_dw > 0.0:
        c_obj, W_obj = add_dw_chain_penalty(c_obj, W_obj, n_slots, K, C_dw)
    return c_obj, W_obj, const_obj


def qubo_to_ising(
    c: np.ndarray, W_upper: np.ndarray, const: float = 0.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert E(u) = const + c^T u + u^T W_upper u (u in {0,1}^n) to Ising s = 2u - 1."""
    c_arr = np.asarray(c, dtype=np.float64)
    W = np.triu(np.asarray(W_upper, dtype=np.float64), k=1)
    h = 0.5 * c_arr + 0.25 * np.sum(W + W.T, axis=1)
    J_upper = 0.25 * W
    const_ising = float(const + 0.5 * np.sum(c_arr) + 0.25 * np.sum(W))
    return h, J_upper, const_ising


def compute_dr_ising(h: np.ndarray, J_upper: np.ndarray, eps: float = 1e-12) -> float:
    """Ising dynamic range DR_Ising = max(|h|, |J|) / min_{!=0}(|h|, |J|)."""
    vals = np.concatenate([np.abs(h).ravel(), np.abs(J_upper[np.triu_indices_from(J_upper, k=1)])])
    nz = vals[vals > eps]
    return 1.0 if nz.size == 0 else float(np.max(nz) / np.min(nz))
