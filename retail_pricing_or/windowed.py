"""Two-stage windowed matheuristics (CT / CT2D), exact frozen-boundary transfer,
single-threaded Fix-and-Optimize HiGHS, slack-free Adaptive AL-Window
(Hestenes-Powell with SA / dSB / Noisy20 under DR_q20 <= 20), and unrestricted
global CPU baselines (Global_Tabu, Global_Discrete_SA) with strict total-time
accounting t_total = t_prep + t_solve (Sec. 6.1-6.4, Eqs. (8)-(9), Alg. 2;
Online Supplement S6, Alg. S2).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import highspy
import numpy as np
from scipy import sparse

from .domain_wall import dw_decode_tiers, dw_encode_tiers
from .instances import MultiTierInstance
from .persistence import guarded_lagrangian_probe


def qubo_sym_to_ising(
    c: np.ndarray,
    Q_sym: np.ndarray,
    const: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert symmetric zero-diagonal QUBO E(u) = const + c^T u + 0.5 u^T Q_sym u
    (u in {0,1}^n) to symmetric Ising H(s) = E0 + h^T s + 0.5 s^T J_sym s (s = 2u - 1).
    """
    c_arr = np.asarray(c, dtype=np.float64)
    Q = 0.5 * (np.asarray(Q_sym, dtype=np.float64) + np.asarray(Q_sym, dtype=np.float64).T)
    np.fill_diagonal(Q, 0.0)
    h = 0.5 * c_arr + 0.25 * np.sum(Q, axis=1)
    J_sym = 0.25 * Q
    E0 = float(const + 0.5 * np.sum(c_arr) + 0.125 * np.sum(Q))
    return h, J_sym, E0


def _dr_stats_ising(h: np.ndarray, J_sym: np.ndarray, levels: int = 20, eps: float = 1e-12) -> dict[str, float]:
    n = len(h)
    iu = np.triu_indices(n, k=1)
    j_vals = np.abs(J_sym[iu]) if len(iu[0]) > 0 else np.zeros(0, dtype=np.float64)
    h_vals = np.abs(h)
    all_vals = np.concatenate([h_vals, j_vals])
    nz = all_vals[all_vals > eps]
    if nz.size == 0:
        return {"dr_raw": 1.0, "dr_q20": 1.0}
    scale = float(np.max(nz))
    dr_raw = float(scale / float(np.min(nz)))
    q_all = np.round((all_vals / scale) * float(levels)) / float(levels)
    q_nz = q_all[q_all > eps]
    dr_q20 = 1.0 if q_nz.size == 0 else float(np.max(q_nz) / np.min(q_nz))
    return {"dr_raw": dr_raw, "dr_q20": dr_q20}


def quantize_ising_20level(
    h: np.ndarray,
    J_sym: np.ndarray,
    levels: int = 20,
    sigma_h: float = 0.05,
    sigma_J: float = 0.02,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Uniform L-level Ising quantization (guaranteeing DR_q20 <= levels on quantized levels)
    plus active-edge Gaussian control noise (sigma_h=0.05, sigma_J=0.02) [Sec. 6.2].
    """
    if rng is None:
        rng = np.random.default_rng(0)
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = 0.5 * (np.asarray(J_sym, dtype=np.float64) + np.asarray(J_sym, dtype=np.float64).T)
    np.fill_diagonal(J_arr, 0.0)
    n = len(h_arr)
    iu = np.triu_indices(n, k=1)

    max_h = float(np.max(np.abs(h_arr))) if n > 0 else 0.0
    max_J = float(np.max(np.abs(J_arr[iu]))) if len(iu[0]) > 0 else 0.0
    scale = max(max_h, max_J)
    if scale <= 1e-15:
        return np.zeros_like(h_arr), np.zeros_like(J_arr), 1.0

    h_q = np.round((h_arr / scale) * float(levels)) / float(levels)
    J_q_u = np.round((J_arr[iu] / scale) * float(levels)) / float(levels) if len(iu[0]) > 0 else np.zeros(0)

    nz_h = np.abs(h_q[np.abs(h_q) > 1e-12])
    nz_j = np.abs(J_q_u[np.abs(J_q_u) > 1e-12])
    nz_all = np.concatenate([nz_h, nz_j])
    dr_q = 1.0 if nz_all.size == 0 else float(np.max(nz_all) / np.min(nz_all))

    h_noisy = h_q + (rng.normal(0.0, sigma_h, size=n) if sigma_h > 0.0 else 0.0)
    J_noisy = np.zeros_like(J_arr)
    if len(iu[0]) > 0:
        if sigma_J > 0.0:
            active = np.abs(J_arr[iu]) > 1e-12
            j_u_noisy = J_q_u + np.where(active, rng.normal(0.0, sigma_J, size=len(iu[0])), 0.0)
        else:
            j_u_noisy = J_q_u
        J_noisy[iu] = j_u_noisy
        J_noisy = J_noisy + J_noisy.T
        np.fill_diagonal(J_noisy, 0.0)

    return h_noisy * scale, J_noisy * scale, dr_q


def compute_local_window_cdw(
    c_lam_S: np.ndarray,
    Q_SS: np.ndarray,
    local_blocks: Sequence[Sequence[int]],
    safety: float = 1.10,
) -> float:
    """Tight local 1-flip submodular DW chain penalty C_dw^win on active window S."""
    Q_pos = np.sum(np.maximum(0.0, Q_SS), axis=1)
    Q_neg = np.sum(np.maximum(0.0, -Q_SS), axis=1)
    c_req = 0.0
    for blk in local_blocks:
        if len(blk) < 2:
            continue
        for pos in range(len(blk) - 1):
            p, q = int(blk[pos]), int(blk[pos + 1])
            drop_q = max(0.0, -float(c_lam_S[q]) + float(Q_neg[q]))
            raise_p = max(0.0, float(c_lam_S[p]) + float(Q_pos[p]))
            c_req = max(c_req, safety * min(drop_q, raise_p))
    return float(max(c_req, 1e-3))


@dataclass
class WindowSubproblem:
    """Active DW window subproblem with exact frozen-boundary transfer [Sec. 6.1, Eq. (8)]."""

    slots: list[int]
    var_idx: np.ndarray
    local_blocks: list[list[int]]
    u0_S: np.ndarray
    c_eff: np.ndarray
    Q_SS: np.ndarray
    const_F: float
    h_eff: np.ndarray
    J_SS: np.ndarray
    E0_ising: float
    A_S: np.ndarray
    b_rem: np.ndarray
    lam_star: np.ndarray
    C_dw_win: float
    dr_raw: float
    dr_q20: float

    @property
    def n_w(self) -> int:
        return int(len(self.var_idx))

    def eval_obj_energy(self, u_S: np.ndarray) -> float:
        uf = np.asarray(u_S, dtype=np.float64)
        return float(self.const_F + np.dot(self.c_eff, uf) + 0.5 * float(uf @ self.Q_SS @ uf))

    def eval_obj_profit(self, u_S: np.ndarray) -> float:
        return -self.eval_obj_energy(u_S)

    def eval_obj_ising(self, s_S: np.ndarray) -> float:
        sf = np.asarray(s_S, dtype=np.float64)
        return float(self.E0_ising + np.dot(self.h_eff, sf) + 0.5 * float(sf @ self.J_SS @ sf))

    def is_dw_valid_local(self, u_S: np.ndarray) -> bool:
        ub = np.rint(u_S).astype(np.int64)
        if not np.all((ub == 0) | (ub == 1)):
            return False
        for blk in self.local_blocks:
            for pos in range(len(blk) - 1):
                if ub[blk[pos]] < ub[blk[pos + 1]]:
                    return False
        return True

    def is_feasible_local(self, u_S: np.ndarray, tol: float = 1e-8) -> bool:
        if not self.is_dw_valid_local(u_S):
            return False
        if self.A_S.shape[0] > 0:
            uf = np.rint(u_S).astype(np.float64)
            if float(np.max(self.A_S @ uf - self.b_rem)) > tol:
                return False
        return True


def extract_window_subproblem(
    c_obj: np.ndarray,
    Q_sym_full: np.ndarray,
    const_obj: float,
    A_le: np.ndarray,
    b_le: np.ndarray,
    lam_star_full: np.ndarray,
    u_curr: np.ndarray,
    active_slots: Sequence[int],
    slot_free_vars: dict[int, list[int]],
    full_grad: np.ndarray | None = None,
) -> WindowSubproblem:
    """Extract an active DW window with exact frozen-boundary transfer [Sec. 6.1, Eq. (8)]:
        c_q^eff = c_{0,q} + sum_{q' in F} Q_{sym, q q'} u_{q'},
        h_q^eff = h_q + sum_{q' in F} J_{sym, q q'} s_{q'},
        b_rem   = b_le - A_F u_F.
    """
    u_f = np.asarray(u_curr, dtype=np.float64)
    n = len(c_obj)
    S_slots = [int(s) for s in active_slots if int(s) in slot_free_vars and len(slot_free_vars[int(s)]) > 0]
    if not S_slots:
        raise ValueError("active_slots contains no unfixed DW variables.")

    var_list: list[int] = []
    local_blocks: list[list[int]] = []
    for s in S_slots:
        fvs = slot_free_vars[s]
        start = len(var_list)
        var_list.extend(fvs)
        local_blocks.append(list(range(start, start + len(fvs))))

    var_idx = np.asarray(var_list, dtype=np.int64)
    n_w = len(var_idx)
    u0_S = np.rint(u_f[var_idx]).astype(np.int8)

    Q_SS = 0.5 * (Q_sym_full[np.ix_(var_idx, var_idx)] + Q_sym_full[np.ix_(var_idx, var_idx)].T)
    np.fill_diagonal(Q_SS, 0.0)

    mask_F = np.ones(n, dtype=bool)
    mask_F[var_idx] = False
    u_S_f = u_f[var_idx]
    u_F_f = u_f[mask_F]

    if full_grad is not None:
        c_eff = full_grad[var_idx] - Q_SS @ u_S_f
        E_full = float(const_obj) + 0.5 * float(np.dot(c_obj + full_grad, u_f))
    else:
        c_eff = c_obj[var_idx] + Q_sym_full[np.ix_(var_idx, mask_F)] @ u_F_f
        E_full = float(const_obj) + float(np.dot(c_obj, u_f)) + 0.5 * float(u_f @ Q_sym_full @ u_f)
    const_F = float(E_full - (float(np.dot(c_eff, u_S_f)) + 0.5 * float(u_S_f @ Q_SS @ u_S_f)))

    # Direct Ising boundary transfer h^eff = h[W] + J[W, F] s[F] [Eq. (8)].
    h_glob, J_glob, E0_glob = qubo_sym_to_ising(c_obj, Q_sym_full, const_obj)
    s_f = 2.0 * u_f - 1.0
    s_F = s_f[mask_F]
    J_SS = J_glob[np.ix_(var_idx, var_idx)].copy()
    np.fill_diagonal(J_SS, 0.0)
    h_eff = h_glob[var_idx] + J_glob[np.ix_(var_idx, mask_F)] @ s_F
    E0_ising = float(
        E0_glob
        + float(np.dot(h_glob[mask_F], s_F))
        + 0.5 * float(s_F @ J_glob[np.ix_(mask_F, mask_F)] @ s_F)
    )

    if A_le.shape[0] > 0:
        A_S_all = A_le[:, var_idx]
        act_ids = np.nonzero(np.any(np.abs(A_S_all) > 1e-14, axis=1))[0].astype(np.int64)
        A_S = A_S_all[act_ids].copy()
        b_rem = b_le[act_ids] - (A_le[act_ids] @ u_f - A_S @ u_S_f)
        lam_act = lam_star_full[act_ids].copy() if len(lam_star_full) > 0 else np.zeros(len(act_ids))
    else:
        A_S = np.zeros((0, n_w), dtype=np.float64)
        b_rem = np.zeros(0, dtype=np.float64)
        lam_act = np.zeros(0, dtype=np.float64)

    C_dw_win = compute_local_window_cdw(c_eff, Q_SS, local_blocks, safety=1.10)
    dr = _dr_stats_ising(h_eff, J_SS, levels=20)
    return WindowSubproblem(
        slots=S_slots,
        var_idx=var_idx,
        local_blocks=local_blocks,
        u0_S=u0_S,
        c_eff=c_eff,
        Q_SS=Q_SS,
        const_F=const_F,
        h_eff=h_eff,
        J_SS=J_SS,
        E0_ising=E0_ising,
        A_S=A_S,
        b_rem=b_rem,
        lam_star=lam_act,
        C_dw_win=C_dw_win,
        dr_raw=dr["dr_raw"],
        dr_q20=dr["dr_q20"],
    )


def verify_boundary_transfer(
    c_obj: np.ndarray,
    Q_sym_full: np.ndarray,
    const_obj: float,
    A_le: np.ndarray,
    b_le: np.ndarray,
    u_curr: np.ndarray,
    sub: WindowSubproblem,
    n_samples: int = 32,
    seed: int = 0,
) -> dict[str, float]:
    """Verify exact QUBO, Ising, and residual-constraint equivalence of Eq. (8) across
    random binary assignments on active window W (all errors < 1e-12).
    """
    rng = np.random.default_rng(int(seed))
    h_eff_from_ceff, _, _ = qubo_sym_to_ising(sub.c_eff, sub.Q_SS, sub.const_F)
    max_heff_err = float(np.max(np.abs(sub.h_eff - h_eff_from_ceff))) if sub.n_w > 0 else 0.0
    max_qubo_err = 0.0
    max_ising_err = 0.0
    max_rhs_err = 0.0

    act_rows = np.nonzero(np.any(np.abs(A_le[:, sub.var_idx]) > 1e-14, axis=1))[0] if A_le.shape[0] > 0 else np.zeros(0, dtype=np.int64)
    for _ in range(n_samples):
        u_S = rng.integers(0, 2, size=sub.n_w).astype(np.float64)
        u_full = np.asarray(u_curr, dtype=np.float64).copy()
        u_full[sub.var_idx] = u_S
        e_full = float(const_obj + np.dot(c_obj, u_full) + 0.5 * float(u_full @ Q_sym_full @ u_full))
        e_win = sub.eval_obj_energy(u_S)
        e_ising = sub.eval_obj_ising(2.0 * u_S - 1.0)
        max_qubo_err = max(max_qubo_err, abs(e_full - e_win))
        max_ising_err = max(max_ising_err, abs(e_full - e_ising))
        if len(act_rows) > 0:
            g_full = A_le[act_rows] @ u_full - b_le[act_rows]
            g_win = sub.A_S @ u_S - sub.b_rem
            max_rhs_err = max(max_rhs_err, float(np.max(np.abs(g_full - g_win))))

    return {
        "max_heff_err": max_heff_err,
        "max_qubo_err": max_qubo_err,
        "max_ising_err": max_ising_err,
        "max_rhs_err": max_rhs_err,
    }


def compute_2flip_expansion(
    c_vec: np.ndarray,
    Q_sym: np.ndarray,
    u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2nd-order flip-space expansion Delta H(z) = a^T z + 0.5 z^T K z [Sec. 6.1]."""
    uf = np.asarray(u, dtype=np.float64)
    delta = 1.0 - 2.0 * uf
    a = delta * (np.asarray(c_vec, dtype=np.float64) + Q_sym @ uf)
    K_mat = (delta[:, None] * Q_sym) * delta[None, :]
    np.fill_diagonal(K_mat, 0.0)
    return a, K_mat


def coupling_heterogeneity_cv(K_mat: np.ndarray, active_idx: Sequence[int] | None = None) -> float:
    """Coupling heterogeneity activation diagnostic CV([K_{pq}]^-) [Sec. 6.2]."""
    K_sub = K_mat[np.ix_(active_idx, active_idx)] if active_idx is not None else K_mat
    if K_sub.shape[0] < 2:
        return 0.0
    vals = K_sub[np.triu_indices(K_sub.shape[0], k=1)]
    neg_vals = -vals[vals < -1e-12]
    if len(neg_vals) < 2:
        return 0.0
    return float(np.std(neg_vals, ddof=1) / max(float(np.mean(neg_vals)), 1e-12))


def select_window_ct(
    u_curr: np.ndarray,
    unfixed_skus: Sequence[int],
    sku_free_vars: dict[int, list[int]],
    tau_sku: np.ndarray,
    W_sku: int,
    c_lam_full: np.ndarray,
    Q_sym_full: np.ndarray,
    tabu_decay: float = 0.80,
    tabu_eps_scale: float = 0.50,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], np.ndarray]:
    """Single-period Coupling-Tabu (CT) selector maximizing aggregated negative flip couplings
    W_ij^neg = sum [K_{pq}]^- under decaying tabu memory tau <- 0.80 tau + 1_{S} [Sec. 6.1].
    """
    if rng is None:
        rng = np.random.default_rng(0)
    U_cnt = len(unfixed_skus)
    k_pick = min(int(W_sku), U_cnt)
    if k_pick == U_cnt:
        new_tau = tabu_decay * tau_sku
        new_tau[:] += 1.0
        return list(unfixed_skus), new_tau

    uf = np.asarray(u_curr, dtype=np.float64)
    a_bit, _ = compute_2flip_expansion(c_lam_full, Q_sym_full, uf)
    delta = 1.0 - 2.0 * uf

    core_vars: list[int] = []
    slices: list[tuple[int, int]] = []
    for sku in unfixed_skus:
        fv = sku_free_vars[int(sku)]
        slices.append((len(core_vars), len(core_vars) + len(fv)))
        core_vars.extend(fv)
    core_arr = np.asarray(core_vars, dtype=np.int64)
    K_core = (delta[core_arr][:, None] * Q_sym_full[np.ix_(core_arr, core_arr)]) * delta[core_arr][None, :]
    np.fill_diagonal(K_core, 0.0)
    K_neg = np.maximum(0.0, -K_core)

    W_neg = np.zeros((U_cnt, U_cnt), dtype=np.float64)
    a_sku = np.zeros(U_cnt, dtype=np.float64)
    for ia in range(U_cnt):
        sa, ea = slices[ia]
        d_a = ea - sa
        u_blk = np.rint(uf[core_arr[sa:ea]]).astype(np.int64)
        cur_r = int(np.sum(u_blk))
        best_dl = float("inf")
        a_blk, K_blk = a_bit[core_arr[sa:ea]], K_core[sa:ea, sa:ea]
        for cand_r in range(d_a + 1):
            if cand_r == cur_r:
                continue
            u_c = np.zeros(d_a, dtype=np.int64)
            if cand_r > 0:
                u_c[:cand_r] = 1
            z = (u_c != u_blk).astype(np.float64)
            dl = float(np.dot(a_blk, z) + 0.5 * float(z @ K_blk @ z))
            best_dl = min(best_dl, dl)
        a_sku[ia] = best_dl if math.isfinite(best_dl) else 0.0
        for ib in range(ia + 1, U_cnt):
            sb, eb = slices[ib]
            w_ab = float(np.sum(K_neg[sa:ea, sb:eb]))
            W_neg[ia, ib] = w_ab
            W_neg[ib, ia] = w_ab

    row_sums = np.sum(W_neg, axis=1)
    pos_rows = row_sums[row_sums > 1e-12]
    scale_ref = float(np.median(pos_rows)) if pos_rows.size > 0 else float(np.median(np.abs(a_sku)) + 1.0)
    a_tilde = a_sku + tabu_eps_scale * max(scale_ref, 0.5) * tau_sku

    neg_a = -a_tilde
    M_mat = np.maximum(neg_a[:, None] + neg_a[None, :] + W_neg, np.maximum(neg_a[:, None], neg_a[None, :]))
    M_mat = M_mat + 1e-9 * rng.random((U_cnt, U_cnt))
    np.fill_diagonal(M_mat, -1e18)
    i0, j0 = divmod(int(np.argmax(M_mat)), U_cnt)

    selected = [i0] if k_pick == 1 else [i0, j0]
    in_sel = np.zeros(U_cnt, dtype=bool)
    in_sel[selected] = True
    conn = np.sum(W_neg[:, selected], axis=1)
    while len(selected) < k_pick:
        gains = conn - a_tilde + 1e-9 * rng.random(U_cnt)
        gains[in_sel] = -1e18
        nxt = int(np.argmax(gains))
        selected.append(nxt)
        in_sel[nxt] = True
        conn += W_neg[:, nxt]

    new_tau = tabu_decay * tau_sku
    new_tau[selected] += 1.0
    return [int(unfixed_skus[idx]) for idx in selected], new_tau


def select_window_ct2d(
    T: int,
    M: int,
    u_curr: np.ndarray,
    unfixed_slots: Sequence[int],
    slot_free_vars: dict[int, list[int]],
    tau_slot: np.ndarray,
    c_lam_full: np.ndarray,
    Q_sym_full: np.ndarray,
    T_win: int = 2,
    W_sku: int = 4,
    max_q: int = 24,
    tabu_decay: float = 0.80,
    rng: np.random.Generator | None = None,
    grad_lam_pre: np.ndarray | None = None,
    t0_override: int | None = None,
) -> tuple[list[int], np.ndarray]:
    """Two-dimensional spatio-temporal Coupling-Tabu selector CT2D [Sec. 6.1, Alg. 2;
    Online Supplement Alg. S2] over contiguous T_win-week slices with decay rho = 0.80.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_slots = T * M
    unfixed_set = {int(s) for s in unfixed_slots}
    if not unfixed_set:
        return [], tau_slot

    u_f = np.asarray(u_curr, dtype=np.float64)
    delta = 1.0 - 2.0 * u_f
    grad_lam = grad_lam_pre if grad_lam_pre is not None else (c_lam_full + Q_sym_full @ u_f)
    a_var = delta * grad_lam

    slot_a = np.zeros(n_slots, dtype=np.float64)
    for s in unfixed_set:
        slot_a[s] = float(np.min(a_var[slot_free_vars[s]]))
    scale_a = max(1e-6, float(np.median(np.abs(slot_a[list(unfixed_set)]))))
    slot_score = -slot_a / scale_a - 0.85 * tau_slot + rng.normal(0.0, 0.05, size=n_slots)

    tw = min(int(T_win), T)
    if t0_override is not None:
        best_t0 = int(t0_override) % max(1, T - tw + 1)
    else:
        best_t0, best_sc = 0, -float("inf")
        for t0 in range(T - tw + 1):
            cand_s = [t * M + i for t in range(t0, t0 + tw) for i in range(M) if (t * M + i) in unfixed_set]
            if cand_s:
                sc = float(np.mean(slot_score[cand_s])) + 0.15 * math.sqrt(len(cand_s))
                if sc > best_sc:
                    best_sc, best_t0 = sc, t0

    weeks_sel = list(range(best_t0, best_t0 + tw))
    cand_skus: list[int] = []
    sku_slots: dict[int, list[int]] = {}
    sku_q: dict[int, int] = {}
    for i in range(M):
        sl = [t * M + i for t in weeks_sel if (t * M + i) in unfixed_set]
        if sl:
            cand_skus.append(i)
            sku_slots[i] = sl
            sku_q[i] = sum(len(slot_free_vars[s]) for s in sl)

    if not cand_skus:
        chosen: list[int] = []
        q_tot = 0
        for s in sorted(unfixed_set, key=lambda x: -slot_score[x]):
            qc = len(slot_free_vars[s])
            if q_tot + qc <= max_q or not chosen:
                chosen.append(s)
                q_tot += qc
        tau_new = tabu_decay * tau_slot
        tau_new[chosen] += 1.0
        return sorted(chosen), tau_new

    m_c = len(cand_skus)
    sku_vars = [np.asarray([v for s in sku_slots[i] for v in slot_free_vars[s]], dtype=np.int64) for i in cand_skus]
    sku_base = np.array([float(np.sum(slot_score[sku_slots[i]])) for i in cand_skus], dtype=np.float64)
    for idx_i, v_i in enumerate(sku_vars):
        if len(v_i) >= 2:
            K_ii = (delta[v_i][:, None] * delta[v_i][None, :]) * Q_sym_full[np.ix_(v_i, v_i)]
            sku_base[idx_i] += 0.35 * float(np.sum(np.maximum(0.0, -K_ii))) / max(scale_a, 1.0)

    seed_loc = int(np.argmax(sku_base))
    sel_loc = [seed_loc]
    sel_set = {seed_loc}
    q_used = sku_q[cand_skus[seed_loc]]
    max_skus = max(1, int(W_sku))

    while len(sel_loc) < m_c and q_used < max_q:
        if len(sel_loc) >= max_skus and q_used >= max_q - 2:
            break
        cur_vars = np.concatenate([sku_vars[idx_s] for idx_s in sel_loc])
        d_cur = delta[cur_vars]
        best_j, best_gain = -1, -float("inf")
        for idx_j in range(m_c):
            if idx_j in sel_set or q_used + sku_q[cand_skus[idx_j]] > max_q:
                continue
            v_j = sku_vars[idx_j]
            K_jc = (delta[v_j][:, None] * d_cur[None, :]) * Q_sym_full[np.ix_(v_j, cur_vars)]
            neg_coup = float(np.sum(np.maximum(0.0, -K_jc))) / max(scale_a, 1.0)
            gain = 1.25 * neg_coup + 0.45 * sku_base[idx_j]
            if gain > best_gain:
                best_gain, best_j = gain, idx_j
        if best_j < 0:
            break
        sel_loc.append(best_j)
        sel_set.add(best_j)
        q_used += sku_q[cand_skus[best_j]]
        if len(sel_loc) >= max_skus and q_used >= min(max_q, max_skus * 3):
            break

    chosen_slots = sorted(s for idx_s in sel_loc for s in sku_slots[cand_skus[idx_s]])
    tau_new = tabu_decay * tau_slot
    tau_new[chosen_slots] += 1.0
    return chosen_slots, tau_new


def select_window_random(
    unfixed_slots: Sequence[int],
    slot_free_vars: dict[int, list[int]],
    max_slots: int = 8,
    max_q: int = 24,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Random-block (RB) window selector baseline for selector-vs-solver ablation [Sec. 6.2]."""
    if rng is None:
        rng = np.random.default_rng(0)
    order = rng.permutation(len(unfixed_slots))
    chosen: list[int] = []
    q_used = 0
    for idx in order:
        s = int(unfixed_slots[int(idx)])
        qc = len(slot_free_vars[s])
        if (q_used + qc <= max_q or not chosen) and len(chosen) < max_slots:
            chosen.append(s)
            q_used += qc
        if len(chosen) >= max_slots or q_used >= max_q:
            break
    return sorted(chosen)


def solve_window_fo_highs(
    sub: WindowSubproblem,
    time_limit_s: float = 0.50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact single-threaded HiGHS Fix-and-Optimize DW MILP on window W [Sec. 6.2, Alg. 2]."""
    t0 = time.perf_counter()
    n = sub.n_w
    Q = sub.Q_SS
    iu, iv = np.nonzero(np.triu(np.abs(Q) > 1e-12, k=1))
    m_edges = len(iu)
    n_tot = n + m_edges

    c_obj = np.zeros(n_tot, dtype=np.float64)
    c_obj[:n] = sub.c_eff
    if m_edges > 0:
        c_obj[n:] = Q[iu, iv]

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rub_l: list[float] = []
    rid = 0

    for blk in sub.local_blocks:
        for pos in range(len(blk) - 1):
            rows.extend([rid, rid])
            cols.extend([int(blk[pos + 1]), int(blk[pos])])
            vals.extend([1.0, -1.0])
            rub_l.append(0.0)
            rid += 1

    for row_idx in range(sub.A_S.shape[0]):
        a_row = sub.A_S[row_idx]
        nz = np.nonzero(np.abs(a_row) > 1e-15)[0]
        if nz.size > 0:
            rows.extend([rid] * len(nz))
            cols.extend(nz.tolist())
            vals.extend(a_row[nz].tolist())
            rub_l.append(float(sub.b_rem[row_idx]))
            rid += 1

    for e_idx in range(m_edges):
        p, q, y = int(iu[e_idx]), int(iv[e_idx]), n + e_idx
        if float(Q[p, q]) > 0.0:
            rows.extend([rid, rid, rid]); cols.extend([p, q, y]); vals.extend([1.0, 1.0, -1.0]); rub_l.append(1.0); rid += 1
        else:
            rows.extend([rid, rid]); cols.extend([y, p]); vals.extend([1.0, -1.0]); rub_l.append(0.0); rid += 1
            rows.extend([rid, rid]); cols.extend([y, q]); vals.extend([1.0, -1.0]); rub_l.append(0.0); rid += 1

    A_c = sparse.csc_matrix((vals, (rows, cols)), shape=(rid, n_tot), dtype=np.float64)
    A_c.sort_indices()

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("time_limit", max(0.03, float(time_limit_s)))
    h.setOptionValue("mip_rel_gap", 1e-8)

    lp = highspy.HighsLp()
    lp.num_col_ = int(n_tot)
    lp.num_row_ = int(rid)
    lp.col_cost_ = c_obj
    lp.col_lower_ = np.zeros(n_tot, dtype=np.float64)
    lp.col_upper_ = np.ones(n_tot, dtype=np.float64)
    lp.row_lower_ = np.full(rid, -highspy.kHighsInf, dtype=np.float64)
    lp.row_upper_ = np.asarray(rub_l, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A_c.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A_c.indices.astype(np.int32)
    lp.a_matrix_.value_ = A_c.data.astype(np.float64)
    lp.integrality_ = [
        highspy.HighsVarType.kInteger if idx < n else highspy.HighsVarType.kContinuous
        for idx in range(n_tot)
    ]
    h.passModel(lp)
    h.run()
    sol = h.getSolution()

    u_sol = sub.u0_S.copy()
    if len(sol.col_value) == n_tot:
        cand = np.rint(np.asarray(sol.col_value[:n], dtype=np.float64)).astype(np.int8)
        if sub.is_feasible_local(cand) and sub.eval_obj_energy(cand) < sub.eval_obj_energy(u_sol) - 1e-12:
            u_sol = cand
    return u_sol, {
        "wall_clock_s": float(time.perf_counter() - t0),
        "optimal": bool(h.getModelStatus() == highspy.HighsModelStatus.kOptimal),
        "raw_feasibility_rate": 1.0,
        "dr_q20": float(sub.dr_q20),
        "dr_raw": float(sub.dr_raw),
    }


def build_al_window_hamiltonian(
    sub: WindowSubproblem,
    lam1: Sequence[float],
    lam2: Sequence[float],
    C_dw_override: float | None = None,
    safety_cdw: float = 1.10,
) -> dict[str, Any]:
    """Assemble slack-free Adaptive AL-Window Hamiltonian H_AL [Sec. 6.2, Eq. (9)]
    absorbing squares via exact binary idempotence u_p^2 = u_p.
    """
    m_rows = sub.A_S.shape[0]
    l1 = np.asarray(lam1, dtype=np.float64)
    l2 = np.asarray(lam2, dtype=np.float64)
    if l1.shape != (m_rows,) or l2.shape != (m_rows,):
        raise ValueError(f"Expected lam1, lam2 of shape ({m_rows},).")

    c_al = sub.c_eff.astype(np.float64).copy()
    Q_al = sub.Q_SS.astype(np.float64).copy()
    const_al = float(sub.const_F)

    for r_idx in range(m_rows):
        a = sub.A_S[r_idx]
        b = float(sub.b_rem[r_idx])
        w1, w2 = float(l1[r_idx]), float(l2[r_idx])
        if abs(w1) > 1e-15:
            c_al += w1 * a
            const_al -= w1 * b
        if abs(w2) > 1e-15:
            const_al += w2 * (b * b)
            c_al += w2 * (a * a - 2.0 * b * a)
            outer = np.outer(a, a)
            np.fill_diagonal(outer, 0.0)
            Q_al += 2.0 * w2 * outer

    np.fill_diagonal(Q_al, 0.0)
    C_dw_al = float(C_dw_override) if C_dw_override is not None else compute_local_window_cdw(c_al, Q_al, sub.local_blocks, safety=safety_cdw)
    for blk in sub.local_blocks:
        for pos in range(len(blk) - 1):
            p, q = int(blk[pos]), int(blk[pos + 1])
            c_al[q] += C_dw_al
            Q_al[p, q] -= C_dw_al
            Q_al[q, p] -= C_dw_al
    np.fill_diagonal(Q_al, 0.0)

    h_al, J_al, E0_al = qubo_sym_to_ising(c_al, Q_al, const_al)
    dr = _dr_stats_ising(h_al, J_al, levels=20)
    return {
        "c_al": c_al,
        "Q_al": Q_al,
        "const_al": const_al,
        "C_dw_al": C_dw_al,
        "h_al": h_al,
        "J_al": J_al,
        "E0_al": E0_al,
        "dr_raw": dr["dr_raw"],
        "dr_q20": dr["dr_q20"],
    }


def _parallel_ising_sa(
    h: np.ndarray,
    J_sym: np.ndarray,
    s_init: np.ndarray,
    n_sweeps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    B, n = s_init.shape
    scale = max(float(np.max(np.abs(h))) if n else 0.0, float(np.max(np.abs(J_sym))) if J_sym.size else 0.0, 1e-9)
    h_s, J_s = h / scale, J_sym / scale
    spins = s_init.astype(np.float64).copy()
    fields = h_s[None, :] + spins @ J_s
    betas = np.geomspace(0.4, 22.0, max(2, n_sweeps))
    for sw in range(n_sweeps):
        beta = float(betas[sw])
        for u in rng.permutation(n):
            dE = -2.0 * spins[:, u] * fields[:, u]
            acc = (dE <= 0.0) | (rng.random(B) < np.exp(-np.clip(beta * dE, -50.0, 50.0)))
            if np.any(acc):
                idx = np.nonzero(acc)[0]
                old_s = spins[idx, u].copy()
                spins[idx, u] = -old_s
                fields[idx, :] += (-2.0 * old_s)[:, None] * J_s[u, :][None, :]
    return spins


def _dsb_sample(
    h: np.ndarray,
    J_sym: np.ndarray,
    n_steps: int,
    batch_size: int,
    rng: np.random.Generator,
    dt: float = 0.70,
) -> np.ndarray:
    """Discrete Simulated Bifurcation (Goto et al. 2021) batch sampler on (h, J_sym)."""
    n = len(h)
    denom = math.sqrt(float(np.sum(J_sym * J_sym)) + float(np.sum(h * h)))
    c0 = 0.5 * math.sqrt(max(n, 1)) / max(denom, 1e-9)
    X = rng.uniform(-0.1, 0.1, size=(n, batch_size))
    Y = rng.uniform(-0.1, 0.1, size=(n, batch_size))
    for step in range(n_steps):
        a_t = step / max(n_steps - 1, 1)
        S = np.where(X >= 0.0, 1.0, -1.0)
        Y += (-(1.0 - a_t) * X - c0 * (h[:, None] + J_sym @ S)) * dt
        X += Y * dt
        over = np.abs(X) > 1.0
        if np.any(over):
            X = np.clip(X, -1.0, 1.0)
            Y = np.where(over, 0.0, Y)
    return np.where(X >= 0.0, 1.0, -1.0).T


def _solve_window_al(
    sub: WindowSubproblem,
    kernel: str,
    rng: np.random.Generator,
    n_outer: int = 2,
    n_sweeps: int = 42,
    batch_size: int = 28,
    dsb_steps: int = 140,
    dsb_batch: int = 64,
    levels: int = 20,
    sigma_h: float = 0.05,
    sigma_J: float = 0.02,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Slack-free Adaptive AL-Window solver with Hestenes-Powell updates and zero hidden repair
    [Sec. 6.2, Eq. (9), Alg. 2].
    """
    t0 = time.perf_counter()
    m_rows = sub.A_S.shape[0]
    max_g = (np.sum(np.maximum(0.0, sub.A_S), axis=1) - sub.b_rem) if m_rows > 0 else np.zeros(0)
    active = max_g > 1e-9

    e_scale = float(np.median(np.abs(sub.c_eff)) + 0.5 * np.median(np.sum(np.abs(sub.Q_SS), axis=1)) + 1.0)
    row_norm_sq = np.maximum(np.sum(sub.A_S * sub.A_S, axis=1), 1.0) if m_rows > 0 else np.ones(0)
    lam1 = np.where(active, np.maximum(sub.lam_star, 0.20 * e_scale / np.sqrt(row_norm_sq)), 0.0)
    lam2 = np.where(active, 0.75 * e_scale / row_norm_sq, 0.0)

    best_u = sub.u0_S.copy()
    best_E = sub.eval_obj_energy(best_u)
    n_feas_tot, n_samp_tot = 0, 0
    last_dr_raw, last_dr_q20 = float(sub.dr_raw), float(sub.dr_q20)

    for outer in range(n_outer):
        al = build_al_window_hamiltonian(sub, lam1, lam2)
        h_use, J_use = al["h_al"], al["J_al"]
        last_dr_raw, last_dr_q20 = float(al["dr_raw"]), float(al["dr_q20"])

        if kernel == "al_sa":
            s_init = rng.choice([-1.0, 1.0], size=(batch_size, sub.n_w))
            s_init[: max(1, batch_size // 4)] = (2.0 * best_u.astype(np.float64) - 1.0)[None, :]
            spins = _parallel_ising_sa(h_use, J_use, s_init, n_sweeps=n_sweeps, rng=rng)
        elif kernel == "al_noisy20":
            h_n, J_n, dr_q = quantize_ising_20level(h_use, J_use, levels=levels, sigma_h=sigma_h, sigma_J=sigma_J, rng=rng)
            last_dr_q20 = float(dr_q)
            s_init = rng.choice([-1.0, 1.0], size=(batch_size, sub.n_w))
            s_init[: max(1, batch_size // 4)] = (2.0 * best_u.astype(np.float64) - 1.0)[None, :]
            spins = _parallel_ising_sa(h_n, J_n, s_init, n_sweeps=n_sweeps, rng=rng)
        elif kernel == "al_dsb":
            spins = _dsb_sample(h_use, J_use, n_steps=dsb_steps, batch_size=dsb_batch, rng=rng)
        else:
            raise ValueError(f"Unknown AL kernel: {kernel!r}")

        bits = (spins > 0.0).astype(np.int8)
        nf = 0
        for b_idx in range(bits.shape[0]):
            cand = bits[b_idx]
            if sub.is_feasible_local(cand):
                nf += 1
                e_c = sub.eval_obj_energy(cand)
                if e_c < best_E - 1e-12:
                    best_E = e_c
                    best_u = cand.copy()
        n_feas_tot += nf
        n_samp_tot += int(bits.shape[0])
        raw_f = float(nf) / float(max(1, bits.shape[0]))

        if outer + 1 < n_outer and m_rows > 0:
            g_batch = bits.astype(np.float64) @ sub.A_S.T - sub.b_rem[None, :]
            mean_viol = np.mean(np.maximum(0.0, g_batch), axis=0)
            mean_slack = np.mean(np.maximum(0.0, -g_batch), axis=0)
            for l_idx in range(m_rows):
                if not active[l_idx]:
                    continue
                if mean_viol[l_idx] > 1e-4:
                    lam1[l_idx] += 1.5 * lam2[l_idx] * mean_viol[l_idx]
                    lam2[l_idx] = min(lam2[l_idx] * 2.2, 40.0 * e_scale / row_norm_sq[l_idx])
                elif raw_f > 0.55 and mean_slack[l_idx] > 0.40:
                    lam1[l_idx] = max(0.0, lam1[l_idx] * 0.45)
                    lam2[l_idx] = max(0.05 * e_scale / row_norm_sq[l_idx], lam2[l_idx] * 0.45)

    return best_u, {
        "wall_clock_s": float(time.perf_counter() - t0),
        "raw_feasibility_rate": float(n_feas_tot) / float(max(1, n_samp_tot)),
        "dr_raw": last_dr_raw,
        "dr_q20": last_dr_q20,
        "n_active_constraints": int(np.sum(active)),
    }


def solve_window_al_sa(
    sub: WindowSubproblem,
    rng: np.random.Generator | None = None,
    n_outer: int = 2,
    n_sweeps: int = 42,
    batch_size: int = 28,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Adaptive AL-Window with vectorized Ising Simulated Annealing [Sec. 6.2]."""
    return _solve_window_al(sub, "al_sa", rng or np.random.default_rng(0), n_outer=n_outer, n_sweeps=n_sweeps, batch_size=batch_size)


def solve_window_al_dsb(
    sub: WindowSubproblem,
    rng: np.random.Generator | None = None,
    n_outer: int = 2,
    dsb_steps: int = 140,
    dsb_batch: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Adaptive AL-Window with Discrete Simulated Bifurcation (dSB) [Sec. 6.2]."""
    return _solve_window_al(sub, "al_dsb", rng or np.random.default_rng(0), n_outer=n_outer, dsb_steps=dsb_steps, dsb_batch=dsb_batch)


def solve_window_al_noisy20(
    sub: WindowSubproblem,
    rng: np.random.Generator | None = None,
    n_outer: int = 2,
    n_sweeps: int = 42,
    batch_size: int = 28,
    levels: int = 20,
    sigma_h: float = 0.05,
    sigma_J: float = 0.02,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Adaptive AL-Window with 20-level quantization (DR_q20 <= 20) and control noise [Sec. 6.2]."""
    return _solve_window_al(
        sub, "al_noisy20", rng or np.random.default_rng(0),
        n_outer=n_outer, n_sweeps=n_sweeps, batch_size=batch_size,
        levels=levels, sigma_h=sigma_h, sigma_J=sigma_J,
    )


def build_feasible_initial_tiers(
    inst: MultiTierInstance,
    fixed: dict[int, int] | None = None,
    time_limit_s: float = 1.0,
) -> np.ndarray:
    """Construct a strictly feasible initial tier vector respecting optional DW fixings."""
    S, d_w = inst.n_slots, inst.d_w
    fixed_map = {} if fixed is None else fixed
    u_zero = np.zeros(inst.n_dw, dtype=np.int64)
    for p, v in fixed_map.items():
        u_zero[int(p)] = int(v)
    k0 = dw_decode_tiers(u_zero, inst.K)
    if k0 is not None and inst.is_feasible(k0):
        return k0

    # Solve linear DW feasibility MILP (maximize own profit pi) via single-threaded HiGHS.
    dw = inst.to_dw_qubo(include_monotonicity=True)
    n_dw = dw["n_dw"]
    A_c = sparse.csc_matrix(dw["A_dw"], dtype=np.float64)
    A_c.sort_indices()
    clb = np.zeros(n_dw, dtype=np.float64)
    cub = np.ones(n_dw, dtype=np.float64)
    for p, v in fixed_map.items():
        clb[int(p)] = float(v)
        cub[int(p)] = float(v)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("time_limit", max(0.1, float(time_limit_s)))
    lp = highspy.HighsLp()
    lp.num_col_ = n_dw
    lp.num_row_ = A_c.shape[0]
    lp.col_cost_ = dw["c_dw"]
    lp.col_lower_ = clb
    lp.col_upper_ = cub
    lp.row_lower_ = np.full(A_c.shape[0], -highspy.kHighsInf, dtype=np.float64)
    lp.row_upper_ = dw["b_dw"]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A_c.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A_c.indices.astype(np.int32)
    lp.a_matrix_.value_ = A_c.data.astype(np.float64)
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n_dw
    h.passModel(lp)
    h.run()
    sol = h.getSolution()
    if len(sol.col_value) == n_dw:
        u_sol = np.rint(np.asarray(sol.col_value, dtype=np.float64)).astype(np.int64)
        k_sol = dw_decode_tiers(u_sol, inst.K)
        if k_sol is not None and inst.is_feasible(k_sol):
            return k_sol
    raise RuntimeError("Could not construct a feasible initial tier assignment.")


def _perturb_feasible_slots(
    inst: MultiTierInstance,
    k_base: np.ndarray,
    slot_allowed: dict[int, list[int]],
    unfixed_slots: Sequence[int],
    A_le: np.ndarray,
    b_le: np.ndarray,
    rng: np.random.Generator,
    frac: float = 0.15,
) -> np.ndarray:
    k_cur = k_base.copy()
    u_cur = dw_encode_tiers(k_cur, inst.K).astype(np.float64)
    lhs = A_le @ u_cur if A_le.shape[0] > 0 else np.zeros(0, dtype=np.float64)
    d_w = inst.d_w
    n_pert = min(len(unfixed_slots), max(2, int(round(frac * len(unfixed_slots)))))
    for s in rng.choice(unfixed_slots, size=n_pert, replace=False):
        s_i = int(s)
        cur_t = int(k_cur[s_i])
        cands = [tv for tv in slot_allowed[s_i] if tv != cur_t]
        rng.shuffle(cands)
        base = s_i * d_w
        for tv in cands:
            du = np.zeros(d_w, dtype=np.float64)
            if tv > cur_t:
                du[cur_t:tv] = 1.0
            else:
                du[tv:cur_t] = -1.0
            if A_le.shape[0] > 0:
                lhs_n = lhs + A_le[:, base : base + d_w] @ du
                if np.any(lhs_n > b_le + 1e-8):
                    continue
                lhs = lhs_n
            k_cur[s_i] = tv
            break
    return dw_encode_tiers(k_cur, inst.K).astype(np.int8)


def run_windowed_matheuristic(
    inst: MultiTierInstance,
    solver: str = "FO_HiGHS",
    selector: str = "CT2D",
    time_budget_s: float = 5.0,
    checkpoints: Sequence[float] | None = None,
    run_stage1_qpbo: bool = True,
    T_win: int = 2,
    W_sku: int = 4,
    max_q: int = 24,
    tabu_decay: float = 0.80,
    seed: int = 0,
) -> dict[str, Any]:
    """Two-stage exact persistence + windowed matheuristic (CT / CT2D / RB) with strict
    total CPU wall-clock accounting t_total = t_prep + t_solve [Sec. 6.1-6.4, Alg. 2].

    `solver` in {"FO_HiGHS", "AL_SA", "AL_dSB", "AL_Noisy20"}.
    `selector` in {"CT", "CT2D", "RB"}.
    """
    t_start = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    ckpts = sorted(float(c) for c in (checkpoints if checkpoints is not None else [time_budget_s]))
    t_max = max(float(time_budget_s), float(ckpts[-1]))

    dw = inst.to_dw_qubo(nbb_linearize=inst.no_back_to_back, include_monotonicity=False)
    c_obj, W_obj, const_obj = dw["c_dw"], dw["W_dw_upper"], dw["const_dw"]
    A_le, b_le = dw["A_dw"], dw["b_dw"]
    Q_sym = W_obj + W_obj.T
    np.fill_diagonal(Q_sym, 0.0)

    k_init = build_feasible_initial_tiers(inst)
    u_init = dw_encode_tiers(k_init, inst.K)
    fixed: dict[int, int] = {}
    lam_star = np.zeros(A_le.shape[0], dtype=np.float64)
    ub_dual = float("inf")

    if run_stage1_qpbo:
        nbb_pairs = None
        if inst.no_back_to_back and inst.T > 1:
            nbb_pairs = [((t - 1) * inst.M + i, t * inst.M + i) for i in range(inst.M) for t in range(1, inst.T)]
        p1 = guarded_lagrangian_probe(
            c_obj, W_obj, const_obj, A_le, b_le, u_init,
            dw_K=inst.K, nbb_pairs=nbb_pairs, max_rounds=2, bundle_iters=20,
        )
        fixed = dict(p1["fixed"])
        lam_star = np.asarray(p1["lam"], dtype=np.float64)
        ub_dual = float(-p1["dual_lb"])
        if fixed:
            k_init = build_feasible_initial_tiers(inst, fixed=fixed)
            u_init = dw_encode_tiers(k_init, inst.K)

    t_prep = float(time.perf_counter() - t_start)
    t_solve_start = time.perf_counter()

    slot_free: dict[int, list[int]] = {}
    slot_allowed: dict[int, list[int]] = {}
    unfixed_slots: list[int] = []
    d_w = inst.d_w
    for s in range(inst.n_slots):
        base = s * d_w
        fvs = [base + r for r in range(d_w) if (base + r) not in fixed]
        slot_free[s] = fvs
        k_min = sum(1 for r in range(d_w) if fixed.get(base + r) == 1)
        k_max = d_w - sum(1 for r in range(d_w) if fixed.get(base + r) == 0)
        slot_allowed[s] = list(range(k_min, k_max + 1))
        if fvs:
            unfixed_slots.append(s)

    u = u_init.astype(np.int8).copy()
    best_u = u.copy()
    best_p = float(inst.evaluate_profit(k_init))
    cert_tol = max(1e-9, 1e-6 * (1.0 + abs(best_p)))

    c_lam_full = c_obj + (A_le.T @ lam_star if len(lam_star) > 0 else 0.0)
    lam_shift = (A_le.T @ lam_star) if len(lam_star) > 0 else np.zeros_like(c_obj)
    full_grad = c_obj + Q_sym @ u.astype(np.float64)

    snap_p: dict[float, float] = {}
    next_ck = 0

    def _elapsed() -> float:
        return t_prep + (time.perf_counter() - t_solve_start)

    def _rec() -> None:
        nonlocal next_ck
        el = _elapsed()
        while next_ck < len(ckpts) and el >= ckpts[next_ck]:
            snap_p[ckpts[next_ck]] = float(best_p)
            next_ck += 1

    _rec()
    tau = np.zeros(inst.n_slots if (selector == "CT2D" and inst.T > 1) else len(unfixed_slots), dtype=np.float64)
    n_windows, n_restarts, max_q_seen = 0, 0, 0
    max_dr_q20 = 1.0
    raw_feas_rates: list[float] = []
    win_in_pass = 0
    slots_per_win = max(1, (T_win if inst.T > 1 else 1) * W_sku)
    wins_per_pass = max(1, int(math.ceil(len(unfixed_slots) / float(slots_per_win))))
    pass_start_p = best_p
    certified = bool(len(unfixed_slots) == 0 or (ub_dual - best_p <= cert_tol))
    n_t_blocks = max(1, inst.T - min(T_win, inst.T) + 1)

    while (not certified) and _elapsed() < t_max:
        if selector == "CT2D" and inst.T > 1:
            S_slots, tau = select_window_ct2d(
                inst.T, inst.M, u, unfixed_slots, slot_free, tau, c_lam_full, Q_sym,
                T_win=T_win, W_sku=W_sku, max_q=max_q, tabu_decay=tabu_decay,
                rng=rng, grad_lam_pre=full_grad + lam_shift, t0_override=(n_windows % n_t_blocks),
            )
        elif selector == "CT" or (selector == "CT2D" and inst.T == 1):
            S_slots, tau = select_window_ct(
                u, unfixed_slots, slot_free, tau, W_sku, c_lam_full, Q_sym,
                tabu_decay=tabu_decay, rng=rng,
            )
        elif selector == "RB":
            S_slots = select_window_random(unfixed_slots, slot_free, max_slots=slots_per_win, max_q=max_q, rng=rng)
        else:
            raise ValueError(f"Unknown selector: {selector!r}")

        if not S_slots or _elapsed() >= t_max:
            break
        sub = extract_window_subproblem(
            c_obj, Q_sym, const_obj, A_le, b_le, lam_star, u, S_slots, slot_free, full_grad=full_grad,
        )
        max_q_seen = max(max_q_seen, sub.n_w)
        rem_t = max(0.05, t_max - _elapsed())

        if solver == "FO_HiGHS":
            new_uS, smeta = solve_window_fo_highs(sub, time_limit_s=min(0.45, rem_t))
        elif solver == "AL_SA":
            new_uS, smeta = solve_window_al_sa(sub, rng=rng)
        elif solver == "AL_dSB":
            new_uS, smeta = solve_window_al_dsb(sub, rng=rng)
        elif solver == "AL_Noisy20":
            new_uS, smeta = solve_window_al_noisy20(sub, rng=rng)
        else:
            raise ValueError(f"Unknown window solver: {solver!r}")

        raw_feas_rates.append(float(smeta.get("raw_feasibility_rate", 1.0)))
        max_dr_q20 = max(max_dr_q20, float(smeta.get("dr_q20", 1.0)))

        diff = new_uS.astype(np.float64) - u[sub.var_idx].astype(np.float64)
        nz = np.nonzero(np.abs(diff) > 0.5)[0]
        if nz.size > 0:
            chg = sub.var_idx[nz]
            u[chg] = new_uS[nz]
            full_grad += Q_sym[:, chg] @ diff[nz]

        k_cur = dw_decode_tiers(u, inst.K)
        if k_cur is not None and inst.is_feasible(k_cur):
            cur_p = float(inst.evaluate_profit(k_cur))
            if cur_p > best_p + 1e-10:
                best_p = cur_p
                best_u = u.copy()
                if ub_dual - best_p <= max(1e-9, 1e-6 * (1.0 + abs(best_p))):
                    certified = True
        else:
            u = best_u.copy()
            full_grad = c_obj + Q_sym @ u.astype(np.float64)

        n_windows += 1
        win_in_pass += 1
        _rec()

        if (not certified) and win_in_pass >= wins_per_pass:
            k_now = dw_decode_tiers(u, inst.K)
            cur_p = float(inst.evaluate_profit(k_now)) if k_now is not None else -float("inf")
            if cur_p <= pass_start_p + 1e-6:
                n_restarts += 1
                k_best_now = dw_decode_tiers(best_u, inst.K)
                assert k_best_now is not None
                u = _perturb_feasible_slots(inst, k_best_now, slot_allowed, unfixed_slots, A_le, b_le, rng)
                full_grad = c_obj + Q_sym @ u.astype(np.float64)
                tau[:] = 0.0
                k_new = dw_decode_tiers(u, inst.K)
                pass_start_p = float(inst.evaluate_profit(k_new)) if k_new is not None else best_p
            else:
                pass_start_p = cur_p
            win_in_pass = 0

    t_solve = float(time.perf_counter() - t_solve_start)
    t_total = t_prep + t_solve
    for ck in ckpts:
        if ck not in snap_p:
            snap_p[ck] = float(best_p)

    k_best = dw_decode_tiers(best_u, inst.K)
    assert k_best is not None
    return {
        "solver": f"{selector}_{solver}",
        "final_profit": float(best_p),
        "feasible": bool(inst.is_feasible(k_best)),
        "k_best": k_best,
        "certified_optimal": bool(certified),
        "n_fixed_stage1": len(fixed),
        "fix_ratio_stage1": float(len(fixed)) / float(max(1, inst.n_dw)),
        "n_windows": n_windows,
        "n_restarts": n_restarts,
        "max_q_win": max_q_seen,
        "max_dr_q20": float(max_dr_q20),
        "mean_raw_feas_rate": float(np.mean(raw_feas_rates)) if raw_feas_rates else 1.0,
        "t_prep": t_prep,
        "t_solve": t_solve,
        "t_total": t_total,
        "by_t": {f"{ck:g}": {"profit": float(snap_p[ck]), "feasible": True} for ck in ckpts},
    }


def solve_global_discrete_sa(
    inst: MultiTierInstance,
    k_init: np.ndarray | None = None,
    time_budget_s: float = 5.0,
    checkpoints: Sequence[float] | None = None,
    epoch_s: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Unrestricted global multi-restart discrete Simulated Annealing (single-slot moves,
    2-slot swaps, and 1-opt feasible polish) with strict t_total = t_prep + t_solve [Sec. 6.3].
    """
    t_prep_start = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    ckpts = sorted(float(c) for c in (checkpoints if checkpoints is not None else [time_budget_s]))
    t_max = max(float(time_budget_s), float(ckpts[-1]))

    dw = inst.to_dw_qubo(nbb_linearize=False, include_monotonicity=False)
    c_dw, W_dw = dw["c_dw"], dw["W_dw_upper"]
    Q_sym = W_dw + W_dw.T
    np.fill_diagonal(Q_sym, 0.0)
    A_le, b_le = dw["A_dw"], dw["b_dw"]

    k_best = build_feasible_initial_tiers(inst) if k_init is None else np.asarray(k_init, dtype=np.int64).ravel().copy()
    t_prep = float(time.perf_counter() - t_prep_start)
    t_solve_start = time.perf_counter()

    S, K, d_w = inst.n_slots, inst.K, inst.d_w
    best_E = -float(inst.evaluate_profit(k_best))
    T0 = max(2.5, 0.05 * abs(best_E) / max(1.0, math.sqrt(S)))
    T1 = 0.015
    snap_p: dict[float, float] = {}
    next_ck = 0

    def _elapsed() -> float:
        return t_prep + (time.perf_counter() - t_solve_start)

    def _rec() -> None:
        nonlocal next_ck
        el = _elapsed()
        while next_ck < len(ckpts) and el >= ckpts[next_ck]:
            snap_p[ckpts[next_ck]] = float(-best_E)
            next_ck += 1

    restarts = 0
    while _elapsed() < t_max:
        ep_start = time.perf_counter()
        ep_end = ep_start + min(epoch_s, max(0.02, t_max - _elapsed()))
        k_cur = k_best.copy()
        u_cur = dw_encode_tiers(k_cur, K).astype(np.float64)
        lhs_cur = A_le @ u_cur if A_le.shape[0] > 0 else np.zeros(0, dtype=np.float64)

        if restarts > 0:
            for _ in range(max(4, S // 5)):
                i = int(rng.integers(0, S))
                old_t, new_t = int(k_cur[i]), int(rng.integers(0, K))
                if new_t == old_t:
                    continue
                base = i * d_w
                du = np.zeros(d_w, dtype=np.float64)
                if new_t > old_t:
                    du[old_t:new_t] = 1.0
                else:
                    du[new_t:old_t] = -1.0
                if A_le.shape[0] > 0:
                    lhs_n = lhs_cur + A_le[:, base : base + d_w] @ du
                    if np.any(lhs_n > b_le + 1e-8):
                        continue
                    lhs_cur = lhs_n
                k_cur[i] = new_t
                u_cur[base : base + d_w] += du

        grad = c_dw + Q_sym @ u_cur
        cur_E = -float(inst.evaluate_profit(k_cur))
        ep_dur = max(0.05, ep_end - ep_start)

        while time.perf_counter() < ep_end and _elapsed() < t_max:
            frac = min(1.0, (time.perf_counter() - ep_start) / ep_dur)
            temp = T0 * ((T1 / T0) ** frac)
            for _ in range(S):
                if rng.random() < 0.70:
                    i = int(rng.integers(0, S))
                    old_t = int(k_cur[i])
                    new_t = int(rng.integers(0, K - 1))
                    if new_t >= old_t:
                        new_t += 1
                    base = i * d_w
                    du = np.zeros(d_w, dtype=np.float64)
                    if new_t > old_t:
                        du[old_t:new_t] = 1.0
                    else:
                        du[new_t:old_t] = -1.0
                    if A_le.shape[0] > 0:
                        lhs_n = lhs_cur + A_le[:, base : base + d_w] @ du
                        if np.any(lhs_n > b_le + 1e-8):
                            continue
                    else:
                        lhs_n = lhs_cur
                    dE = float(np.dot(grad[base : base + d_w], du) + 0.5 * float(du @ Q_sym[base : base + d_w, base : base + d_w] @ du))
                    if dE <= 0.0 or rng.random() < math.exp(-dE / max(temp, 1e-6)):
                        k_cur[i] = new_t
                        u_cur[base : base + d_w] += du
                        grad += Q_sym[:, base : base + d_w] @ du
                        lhs_cur = lhs_n
                        cur_E += dE
                        if cur_E < best_E - 1e-10:
                            best_E, k_best = cur_E, k_cur.copy()
                else:
                    i, j = int(rng.integers(0, S)), int(rng.integers(0, S))
                    if i == j or k_cur[i] == k_cur[j]:
                        continue
                    ti, tj = int(k_cur[i]), int(k_cur[j])
                    bi, bj = i * d_w, j * d_w
                    dui = np.zeros(d_w, dtype=np.float64)
                    duj = np.zeros(d_w, dtype=np.float64)
                    if tj > ti:
                        dui[ti:tj] = 1.0; duj[ti:tj] = -1.0
                    else:
                        dui[tj:ti] = -1.0; duj[tj:ti] = 1.0
                    if A_le.shape[0] > 0:
                        lhs_n = lhs_cur + A_le[:, bi : bi + d_w] @ dui + A_le[:, bj : bj + d_w] @ duj
                        if np.any(lhs_n > b_le + 1e-8):
                            continue
                    else:
                        lhs_n = lhs_cur
                    dE = (
                        float(np.dot(grad[bi : bi + d_w], dui))
                        + float(np.dot(grad[bj : bj + d_w], duj))
                        + 0.5 * float(dui @ Q_sym[bi : bi + d_w, bi : bi + d_w] @ dui)
                        + 0.5 * float(duj @ Q_sym[bj : bj + d_w, bj : bj + d_w] @ duj)
                        + float(dui @ Q_sym[bi : bi + d_w, bj : bj + d_w] @ duj)
                    )
                    if dE <= 0.0 or rng.random() < math.exp(-dE / max(temp, 1e-6)):
                        k_cur[i], k_cur[j] = tj, ti
                        u_cur[bi : bi + d_w] += dui; u_cur[bj : bj + d_w] += duj
                        grad += Q_sym[:, bi : bi + d_w] @ dui + Q_sym[:, bj : bj + d_w] @ duj
                        lhs_cur = lhs_n
                        cur_E += dE
                        if cur_E < best_E - 1e-10:
                            best_E, k_best = cur_E, k_cur.copy()
            _rec()

        # Deterministic 1-opt feasible polish on k_best.
        u_b = dw_encode_tiers(k_best, K).astype(np.float64)
        grad_b = c_dw + Q_sym @ u_b
        lhs_b = A_le @ u_b if A_le.shape[0] > 0 else np.zeros(0, dtype=np.float64)
        improved = True
        while improved and _elapsed() < t_max:
            improved = False
            for i in range(S):
                old_t = int(k_best[i])
                base = i * d_w
                for new_t in range(K):
                    if new_t == old_t:
                        continue
                    du = np.zeros(d_w, dtype=np.float64)
                    if new_t > old_t:
                        du[old_t:new_t] = 1.0
                    else:
                        du[new_t:old_t] = -1.0
                    if A_le.shape[0] > 0:
                        lhs_n = lhs_b + A_le[:, base : base + d_w] @ du
                        if np.any(lhs_n > b_le + 1e-8):
                            continue
                    else:
                        lhs_n = lhs_b
                    dE = float(np.dot(grad_b[base : base + d_w], du) + 0.5 * float(du @ Q_sym[base : base + d_w, base : base + d_w] @ du))
                    if dE < -1e-10:
                        k_best[i] = new_t
                        u_b[base : base + d_w] += du
                        grad_b += Q_sym[:, base : base + d_w] @ du
                        lhs_b = lhs_n
                        best_E += dE
                        old_t = new_t
                        improved = True
            _rec()
        restarts += 1

    t_solve = float(time.perf_counter() - t_solve_start)
    for ck in ckpts:
        if ck not in snap_p:
            snap_p[ck] = float(-best_E)
    return {
        "solver": "Global_Discrete_SA",
        "final_profit": float(inst.evaluate_profit(k_best)),
        "feasible": bool(inst.is_feasible(k_best)),
        "k_best": k_best,
        "restarts": restarts,
        "t_prep": t_prep,
        "t_solve": t_solve,
        "t_total": t_prep + t_solve,
        "by_t": {f"{ck:g}": {"profit": float(snap_p[ck]), "feasible": True} for ck in ckpts},
    }


def solve_global_tabu(
    inst: MultiTierInstance,
    k_init: np.ndarray | None = None,
    time_budget_s: float = 5.0,
    checkpoints: Sequence[float] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Unrestricted global tier-space + 2-slot swap Tabu Search with diversification
    restarts and strict t_total = t_prep + t_solve [Sec. 6.3].
    """
    t_prep_start = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    ckpts = sorted(float(c) for c in (checkpoints if checkpoints is not None else [time_budget_s]))
    t_max = max(float(time_budget_s), float(ckpts[-1]))

    dw = inst.to_dw_qubo(nbb_linearize=False, include_monotonicity=False)
    c_dw, W_dw = dw["c_dw"], dw["W_dw_upper"]
    Q_sym = W_dw + W_dw.T
    np.fill_diagonal(Q_sym, 0.0)
    A_le, b_le = dw["A_dw"], dw["b_dw"]

    k_best = build_feasible_initial_tiers(inst) if k_init is None else np.asarray(k_init, dtype=np.int64).ravel().copy()
    t_prep = float(time.perf_counter() - t_prep_start)
    t_solve_start = time.perf_counter()

    S, K, d_w = inst.n_slots, inst.K, inst.d_w
    best_p = float(inst.evaluate_profit(k_best))
    k_cur = k_best.copy()
    u_cur = dw_encode_tiers(k_cur, K).astype(np.float64)
    grad = c_dw + Q_sym @ u_cur
    lhs_cur = A_le @ u_cur if A_le.shape[0] > 0 else np.zeros(0, dtype=np.float64)
    cur_E = -best_p

    tenure = max(6, min(16, S // 5))
    tabu_until = np.zeros(S, dtype=np.int64)
    pen_w = float(np.median(np.abs(inst.pi)) * 1.5 + 5.0)
    best_pen = cur_E + (pen_w * float(np.sum(np.maximum(0.0, lhs_cur - b_le))) if A_le.shape[0] > 0 else 0.0)
    no_imp, it, restarts = 0, 0, 0
    snap_p: dict[float, float] = {}
    next_ck = 0

    def _elapsed() -> float:
        return t_prep + (time.perf_counter() - t_solve_start)

    def _rec() -> None:
        nonlocal next_ck
        el = _elapsed()
        while next_ck < len(ckpts) and el >= ckpts[next_ck]:
            snap_p[ckpts[next_ck]] = float(best_p)
            next_ck += 1

    while _elapsed() < t_max:
        it += 1
        best_move: Any = None
        best_sc = float("inf")
        best_dE = 0.0

        cand_slots = range(S) if S <= 50 else rng.choice(S, size=36, replace=False)
        for i_raw in cand_slots:
            i = int(i_raw)
            old_t = int(k_cur[i])
            base = i * d_w
            is_tabu = tabu_until[i] > it
            for new_t in range(K):
                if new_t == old_t:
                    continue
                du = np.zeros(d_w, dtype=np.float64)
                if new_t > old_t:
                    du[old_t:new_t] = 1.0
                else:
                    du[new_t:old_t] = -1.0
                dE = float(np.dot(grad[base : base + d_w], du) + 0.5 * float(du @ Q_sym[base : base + d_w, base : base + d_w] @ du))
                if A_le.shape[0] > 0:
                    lhs_n = lhs_cur + A_le[:, base : base + d_w] @ du
                    viol = float(np.sum(np.maximum(0.0, lhs_n - b_le)))
                else:
                    lhs_n, viol = lhs_cur, 0.0
                new_E = cur_E + dE
                sc = new_E + pen_w * viol
                if viol <= 1e-8 and -new_E > best_p + 1e-10:
                    best_p = -new_E
                    k_best = k_cur.copy()
                    k_best[i] = new_t
                    no_imp = 0
                asp = (viol <= 1e-8 and -new_E >= best_p - 1e-10) or (sc < best_pen - 1e-12)
                if (not is_tabu or asp) and sc < best_sc:
                    best_sc, best_dE = sc, dE
                    best_move = ("single", i, new_t, du, lhs_n)

        for _ in range(30):
            i, j = int(rng.integers(0, S)), int(rng.integers(0, S))
            if i == j or k_cur[i] == k_cur[j]:
                continue
            ti, tj = int(k_cur[i]), int(k_cur[j])
            bi, bj = i * d_w, j * d_w
            is_tabu = (tabu_until[i] > it) and (tabu_until[j] > it)
            dui, duj = np.zeros(d_w, dtype=np.float64), np.zeros(d_w, dtype=np.float64)
            if tj > ti:
                dui[ti:tj] = 1.0; duj[ti:tj] = -1.0
            else:
                dui[tj:ti] = -1.0; duj[tj:ti] = 1.0
            if A_le.shape[0] > 0:
                lhs_n = lhs_cur + A_le[:, bi : bi + d_w] @ dui + A_le[:, bj : bj + d_w] @ duj
                viol = float(np.sum(np.maximum(0.0, lhs_n - b_le)))
            else:
                lhs_n, viol = lhs_cur, 0.0
            dE = (
                float(np.dot(grad[bi : bi + d_w], dui))
                + float(np.dot(grad[bj : bj + d_w], duj))
                + 0.5 * float(dui @ Q_sym[bi : bi + d_w, bi : bi + d_w] @ dui)
                + 0.5 * float(duj @ Q_sym[bj : bj + d_w, bj : bj + d_w] @ duj)
                + float(dui @ Q_sym[bi : bi + d_w, bj : bj + d_w] @ duj)
            )
            new_E = cur_E + dE
            sc = new_E + pen_w * viol
            if viol <= 1e-8 and -new_E > best_p + 1e-10:
                best_p = -new_E
                k_best = k_cur.copy()
                k_best[i], k_best[j] = tj, ti
                no_imp = 0
            asp = (viol <= 1e-8 and -new_E >= best_p - 1e-10) or (sc < best_pen - 1e-12)
            if (not is_tabu or asp) and sc < best_sc:
                best_sc, best_dE = sc, dE
                best_move = ("swap", i, j, dui, duj, lhs_n)

        if best_move is None:
            no_imp += 1
        elif best_move[0] == "single":
            _, i, new_t, du, lhs_n = best_move
            base = i * d_w
            k_cur[i] = new_t
            u_cur[base : base + d_w] += du
            grad += Q_sym[:, base : base + d_w] @ du
            lhs_cur = lhs_n
            cur_E += best_dE
            tabu_until[i] = it + tenure
            no_imp += 1
        else:
            _, i, j, dui, duj, lhs_n = best_move
            bi, bj = i * d_w, j * d_w
            k_cur[i], k_cur[j] = k_cur[j], k_cur[i]
            u_cur[bi : bi + d_w] += dui; u_cur[bj : bj + d_w] += duj
            grad += Q_sym[:, bi : bi + d_w] @ dui + Q_sym[:, bj : bj + d_w] @ duj
            lhs_cur = lhs_n
            cur_E += best_dE
            tabu_until[i] = it + tenure
            tabu_until[j] = it + tenure
            no_imp += 1

        if best_sc < best_pen:
            best_pen = best_sc

        if no_imp >= 90:
            restarts += 1
            no_imp = 0
            k_cur = k_best.copy()
            for ks in rng.choice(S, size=max(3, S // 5), replace=False):
                k_cur[int(ks)] = int(rng.integers(0, K))
            u_cur = dw_encode_tiers(k_cur, K).astype(np.float64)
            lhs_cur = A_le @ u_cur if A_le.shape[0] > 0 else np.zeros(0, dtype=np.float64)
            grad = c_dw + Q_sym @ u_cur
            cur_E = -float(inst.evaluate_profit(k_cur))
            best_pen = cur_E + (pen_w * float(np.sum(np.maximum(0.0, lhs_cur - b_le))) if A_le.shape[0] > 0 else 0.0)
            tabu_until[:] = 0
        _rec()

    t_solve = float(time.perf_counter() - t_solve_start)
    for ck in ckpts:
        if ck not in snap_p:
            snap_p[ck] = float(best_p)
    return {
        "solver": "Global_Tabu",
        "final_profit": float(inst.evaluate_profit(k_best)),
        "feasible": bool(inst.is_feasible(k_best)),
        "k_best": k_best,
        "iterations": it,
        "restarts": restarts,
        "t_prep": t_prep,
        "t_solve": t_solve,
        "t_total": t_prep + t_solve,
        "by_t": {f"{ck:g}": {"profit": float(snap_p[ck]), "feasible": True} for ck in ckpts},
    }
