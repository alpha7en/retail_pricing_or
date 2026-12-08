"""Retail pricing problem instances, empirical POS / benchmark loaders, synthetic
generators, and statistical testing utilities (Sec. 3.2, Sec. 4.2, Sec. 6.3;
Online Supplement S2.5, S3).

Supports:
  - Single-period (T=1) and multi-period (T>=2) multi-tier pricing (`MultiTierInstance`)
  - Heterogeneous-tier external benchmarks (`HetMultiTierInstance`)
  - Loaders for Dominick's (int64-validated UPCs), dunnhumby Breakfast, UCI Online Retail,
    Zenodo cross-elastic pricing (CT_10 / SA_50 / MA_500), and Durham reference matrices
  - Synthetic generators: bilinear, Potts clash, threshold-step, fixed-Frobenius centered-rank
    sweep, binary retail BQPs, and coupled multi-period Potts schedules
  - Tie-noise-filtered two-sided Wilcoxon signed-rank test, Holm-Bonferroni correction,
    and zero-denominator-safe normalized gap [Online Supplement S3, Eq. (S16)]
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import wilcoxon

from .domain_wall import (
    ConstrainedBQP,
    DWConstraint,
    LinearConstraint,
    compute_dr_ising,
    dw_decode_tiers,
    dw_encode_tiers,
    encode_dw_qubo,
    lift_dw_constraints,
    qubo_to_ising,
)

DEFAULT_DISCOUNTS: dict[int, np.ndarray] = {
    2: np.array([0.0, 0.20], dtype=np.float64),
    4: np.array([0.0, 0.10, 0.20, 0.30], dtype=np.float64),
    8: np.linspace(0.0, 0.35, 8, dtype=np.float64),
    16: np.linspace(0.0, 0.35, 16, dtype=np.float64),
    30: np.linspace(0.0, 0.35, 30, dtype=np.float64),
}


def deterministic_seed(*parts: int) -> int:
    """Deterministic 31-bit integer seed via SplitMix64 (avoids Python hash randomization)."""
    z = 0x9E3779B97F4A7C15
    mask = 0xFFFFFFFFFFFFFFFF
    for p in parts:
        x = (int(p) & mask) ^ z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        z = (x ^ (x >> 31)) & mask
    return int(z & 0x7FFFFFFF)


def safe_normalized_gap(
    val: float,
    best_ref: float,
    rand_ref: float,
    eps: float = 1e-9,
) -> float:
    """Zero-denominator-safe normalized gap [Online Supplement S3, Eq. (S16)]:
        g_norm(v) = (Pi_ref - v) / max(Pi_ref - Pi_rand, eps).
    """
    denom = max(float(best_ref) - float(rand_ref), float(eps))
    return float((float(best_ref) - float(val)) / denom)


def wilcoxon_pair(
    a: Sequence[float],
    b: Sequence[float],
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test with explicit tie-noise filtering."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError("a and b must be 1D sequences of equal length.")
    diff = arr_a - arr_b
    nz = diff[np.abs(diff) > tol]
    wins = int(np.sum(nz > 0.0))
    losses = int(np.sum(nz < 0.0))
    ties = int(len(diff) - len(nz))

    if len(nz) == 0:
        stat, p_val = 0.0, 1.0
    else:
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        stat, p_val = float(res.statistic), float(res.pvalue)

    return {
        "n": int(len(diff)),
        "n_nonzero": int(len(nz)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_diff": float(np.mean(diff)) if len(diff) else 0.0,
        "median_diff": float(np.median(diff)) if len(diff) else 0.0,
        "wilcoxon_stat": stat,
        "p_raw": p_val,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        running_max = max(running_max, min(1.0, p_val * (m - rank)))
        adj[orig_idx] = running_max
    return adj


def wilcoxon_holm_report(
    pairs: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    tol: float = 1e-9,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Run tie-filtered two-sided Wilcoxon tests across a family with Holm-Bonferroni."""
    names = list(pairs.keys())
    reports: dict[str, dict[str, Any]] = {}
    raw_ps: list[float] = []
    for name in names:
        a, b = pairs[name]
        rep = wilcoxon_pair(a, b, tol=tol)
        reports[name] = rep
        raw_ps.append(rep["p_raw"])
    for name, p_adj in zip(names, holm_bonferroni(raw_ps)):
        reports[name]["p_holm"] = float(p_adj)
        reports[name]["significant_holm"] = bool(p_adj < alpha)
    return reports


@dataclass
class MultiTierInstance:
    """Multi-level, single- or multi-period retail pricing instance [Sec. 3.1, Eq. (1)].

    Slots are indexed s = t * M + i for week t in {0, ..., T-1} and SKU i in {0, ..., M-1}.
    Profit objective to MAXIMIZE:
        Pi(k) = const_offset + sum_s pi[s, k_s] + sum_{s1 < s2} pair_kernels[(s1, s2)][k_{s1}, k_{s2}]
                - lam_menu * sum_{t=1}^{T-1} sum_i |p_{i, k_{i,t}} - p_{i, k_{i,t-1}}|.
    """

    M: int
    K: int
    discounts: np.ndarray
    p_reg: np.ndarray
    cost: np.ndarray
    pi: np.ndarray
    pair_kernels: dict[tuple[int, int], np.ndarray]
    constraints: list[DWConstraint] = field(default_factory=list)
    T: int = 1
    lam_menu: float = 0.0
    price_ladders: np.ndarray | None = None
    no_back_to_back: bool = False
    monthly_blocks: list[tuple[int, list[int], float]] = field(default_factory=list)
    Gamma: np.ndarray | None = None
    is_bilinear: bool = True
    kernel: str = "bilinear"
    const_offset: float = 0.0
    brands: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.M = int(self.M)
        self.K = int(self.K)
        self.T = int(self.T)
        self.discounts = np.asarray(self.discounts, dtype=np.float64).copy()
        self.p_reg = np.asarray(self.p_reg, dtype=np.float64).copy()
        self.cost = np.asarray(self.cost, dtype=np.float64).copy()
        self.pi = np.asarray(self.pi, dtype=np.float64).reshape(self.T * self.M, self.K).copy()
        if self.price_ladders is None:
            self.price_ladders = self.p_reg[:, None] * (1.0 - self.discounts[None, :])
        else:
            self.price_ladders = np.asarray(self.price_ladders, dtype=np.float64).copy()
        if self.brands is None:
            self.brands = np.arange(self.M, dtype=np.int64) % 4
        else:
            self.brands = np.asarray(self.brands, dtype=np.int64).copy()
        norm_pairs: dict[tuple[int, int], np.ndarray] = {}
        for (s1, s2), blk in self.pair_kernels.items():
            a, b = int(s1), int(s2)
            arr = np.asarray(blk, dtype=np.float64)
            if a < b:
                norm_pairs[(a, b)] = arr.copy()
            elif b < a:
                norm_pairs[(b, a)] = arr.T.copy()
            else:
                raise ValueError(f"Self-interaction pair ({a}, {b}) is not allowed.")
        self.pair_kernels = norm_pairs

    @property
    def n_slots(self) -> int:
        return self.T * self.M

    @property
    def d_w(self) -> int:
        return self.K - 1

    @property
    def n_dw(self) -> int:
        return self.n_slots * self.d_w

    def neighbors(self, slot: int) -> list[int]:
        nbrs = [b if a == slot else a for (a, b) in self.pair_kernels if a == slot or b == slot]
        return sorted(nbrs)

    def get_pair_energy(self, s1: int, s2: int) -> np.ndarray:
        """Minimization energy block U_{s1,s2} = -P_{s1,s2}."""
        if s1 < s2:
            blk = self.pair_kernels.get((s1, s2))
            return -blk if blk is not None else np.zeros((self.K, self.K), dtype=np.float64)
        blk = self.pair_kernels.get((s2, s1))
        return -blk.T if blk is not None else np.zeros((self.K, self.K), dtype=np.float64)

    def evaluate_profit(self, k_vec: Sequence[int] | np.ndarray) -> float:
        k = np.asarray(k_vec, dtype=np.int64).ravel()
        if k.size != self.n_slots:
            raise ValueError(f"Expected {self.n_slots} tier entries, got {k.size}.")
        total = float(self.const_offset + np.sum(self.pi[np.arange(self.n_slots), k]))
        for (s1, s2), blk in self.pair_kernels.items():
            total += float(blk[k[s1], k[s2]])
        if self.T > 1 and self.lam_menu > 0.0 and self.price_ladders is not None:
            k_grid = k.reshape(self.T, self.M)
            sku_idx = np.arange(self.M)
            p_grid = self.price_ladders[sku_idx[None, :], k_grid]
            total -= float(self.lam_menu * np.sum(np.abs(p_grid[1:] - p_grid[:-1])))
        return total

    def max_violation(self, k_vec: Sequence[int] | np.ndarray) -> float:
        if not self.constraints:
            return 0.0
        k = np.asarray(k_vec, dtype=np.int64).ravel()
        idx = np.arange(self.n_slots)
        worst = 0.0
        for con in self.constraints:
            lhs = float(np.sum(con.tier_table[idx, k]))
            if con.sense == "le":
                viol = max(0.0, lhs - con.rhs)
            elif con.sense == "ge":
                viol = max(0.0, con.rhs - lhs)
            else:
                viol = abs(lhs - con.rhs)
            worst = max(worst, viol)
        return worst

    def is_feasible(self, k_vec: Sequence[int] | np.ndarray, tol: float = 1e-7) -> bool:
        return self.max_violation(k_vec) <= tol

    def to_dw_qubo(
        self,
        nbb_linearize: bool = False,
        C_dw: float = 0.0,
        include_monotonicity: bool = False,
    ) -> dict[str, Any]:
        """Exact Domain-Wall minimization QUBO (E_0 = -Pi) and slack-free linear constraints."""
        c_dw, W_dw_upper, const_dw = encode_dw_qubo(
            self.pi,
            self.pair_kernels,
            price_ladders=self.price_ladders,
            lam_menu=self.lam_menu,
            n_periods=self.T,
            nbb_linearize=nbb_linearize,
            C_dw=C_dw,
        )
        const_dw -= float(self.const_offset)
        A_dw, b_dw = lift_dw_constraints(
            self.constraints,
            self.n_slots,
            self.K,
            include_monotonicity=include_monotonicity,
        )
        return {
            "n_dw": self.n_dw,
            "d_w": self.d_w,
            "c_dw": c_dw,
            "W_dw_upper": W_dw_upper,
            "const_dw": float(const_dw),
            "A_dw": A_dw,
            "b_dw": b_dw,
        }

    def exact_bruteforce(self) -> dict[str, Any]:
        """Exhaustive enumeration over all K^{n_slots} tier vectors (when <= 100,000)."""
        n_states = self.K ** self.n_slots
        if n_states > 100_000:
            raise ValueError(f"Brute force too large: {self.K}^{self.n_slots} = {n_states}.")
        rem = np.arange(n_states, dtype=np.int64)
        tiers = np.zeros((n_states, self.n_slots), dtype=np.int64)
        for s in range(self.n_slots - 1, -1, -1):
            tiers[:, s] = rem % self.K
            rem //= self.K

        profits = np.full(n_states, self.const_offset, dtype=np.float64)
        for s in range(self.n_slots):
            profits += self.pi[s, tiers[:, s]]
        for (s1, s2), blk in self.pair_kernels.items():
            profits += blk[tiers[:, s1], tiers[:, s2]]
        if self.T > 1 and self.lam_menu > 0.0 and self.price_ladders is not None:
            for i in range(self.M):
                p_i = self.price_ladders[i]
                for t in range(1, self.T):
                    profits -= self.lam_menu * np.abs(p_i[tiers[:, t * self.M + i]] - p_i[tiers[:, (t - 1) * self.M + i]])

        feas = np.ones(n_states, dtype=bool)
        for con in self.constraints:
            lhs = np.zeros(n_states, dtype=np.float64)
            for s in range(self.n_slots):
                lhs += con.tier_table[s, tiers[:, s]]
            if con.sense == "le":
                feas &= lhs <= con.rhs + 1e-9
            elif con.sense == "ge":
                feas &= lhs >= con.rhs - 1e-9
            else:
                feas &= np.abs(lhs - con.rhs) <= 1e-9

        if not np.any(feas):
            return {"feasible_count": 0, "opt_profit": None, "opt_tiers": None}
        feas_idx = np.nonzero(feas)[0]
        best_idx = int(feas_idx[int(np.argmax(profits[feas_idx]))])
        return {
            "feasible_count": int(np.sum(feas)),
            "opt_profit": float(profits[best_idx]),
            "opt_tiers": tiers[best_idx].copy(),
        }


@dataclass
class HetMultiTierInstance:
    """Heterogeneous-tier multi-SKU pricing instance (K_i levels per SKU i).

    Matches the Zenodo cross-elastic pricing benchmark (Perez-Castillo & Lorente 2026):
        Pi(t) = sum_i m_i[t_i] + sum_{(a, b, p_a)} 1[t_a == p_a] * m_b[t_b] * (eta / 100).
    """

    name: str
    prod_ids: list[int]
    K_list: list[int]
    margins: list[np.ndarray]
    m_mat: np.ndarray
    W_sym: np.ndarray
    cross_rows: list[tuple[int, int, int, float]]

    @property
    def M(self) -> int:
        return len(self.prod_ids)

    @property
    def K_max(self) -> int:
        return int(self.m_mat.shape[1])

    def evaluate_profit(self, tiers: Sequence[int] | np.ndarray) -> float:
        t = np.asarray(tiers, dtype=np.int64)
        if len(t) != self.M:
            raise ValueError(f"Expected {self.M} tiers, got {len(t)}.")
        idx = np.arange(self.M)
        own = float(np.sum(self.m_mat[idx, t]))
        pair_mat = self.W_sym[idx, t][:, idx, t]
        return own + 0.5 * float(np.sum(pair_mat))

    def slice_subset(self, indices: Sequence[int], sub_name: str) -> HetMultiTierInstance:
        """Induced sub-instance on a deterministic subset of product indices."""
        idx_list = [int(i) for i in indices]
        old2new = {old: new for new, old in enumerate(idx_list)}
        prod_ids = [self.prod_ids[i] for i in idx_list]
        K_list = [self.K_list[i] for i in idx_list]
        margins = [self.margins[i].copy() for i in idx_list]
        K_max = max(K_list)
        M_sub = len(idx_list)
        m_mat = np.full((M_sub, K_max), -1e12, dtype=np.float64)
        for new_i, old_i in enumerate(idx_list):
            ki = K_list[new_i]
            m_mat[new_i, :ki] = self.margins[old_i]
        W_sym = np.zeros((M_sub, K_max, M_sub, K_max), dtype=np.float64)
        sub_cross: list[tuple[int, int, int, float]] = []
        for ia, ib, pa, eta_pct in self.cross_rows:
            if ia in old2new and ib in old2new:
                na, nb = old2new[ia], old2new[ib]
                sub_cross.append((na, nb, pa, eta_pct))
                kb = K_list[nb]
                vals = margins[nb] * (eta_pct / 100.0)
                W_sym[na, pa, nb, :kb] += vals
                W_sym[nb, :kb, na, pa] += vals
        return HetMultiTierInstance(
            name=sub_name,
            prod_ids=prod_ids,
            K_list=K_list,
            margins=margins,
            m_mat=m_mat,
            W_sym=W_sym,
            cross_rows=sub_cross,
        )


def compute_pos_structural_metrics(
    r: np.ndarray,
    Q: np.ndarray,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Empirical structure metrics for a retail BQP (r, Q) (Sec. 3.2):
    density, halo fraction f_halo, degree statistics, spectral-entropy effective rank,
    margin-to-cross ratios, Ising triangle frustration, and objective DR_Ising.
    """
    r_arr = np.asarray(r, dtype=np.float64).ravel()
    Q_in = np.asarray(Q, dtype=np.float64)
    Q_sym = 0.5 * (Q_in + Q_in.T)
    np.fill_diagonal(Q_sym, 0.0)
    M = int(r_arr.shape[0])
    Qu = np.triu(Q_sym, k=1)

    nz = np.abs(Qu) > tol
    n_edges = int(nz.sum())
    max_edges = M * (M - 1) // 2
    density = float(n_edges / max_edges) if max_edges > 0 else 0.0
    n_halo = int((Qu > tol).sum())
    n_canni = int((Qu < -tol).sum())
    f_halo = float(n_halo / n_edges) if n_edges > 0 else 0.0

    adj = (np.abs(Q_sym) > tol).astype(np.float64)
    degrees = adj.sum(axis=1)

    svals = np.linalg.svd(Q_sym, compute_uv=False)
    s_sum = float(np.sum(svals))
    if s_sum > tol:
        p_sv = svals[svals > tol] / s_sum
        eff_rank = float(math.exp(-float(np.sum(p_sv * np.log(p_sv)))))
    else:
        eff_rank = 0.0

    sum_abs_r = float(np.sum(np.abs(r_arr)))
    sum_abs_Qu = float(np.sum(np.abs(Qu)))
    margin_to_cross_global = float(sum_abs_r / sum_abs_Qu) if sum_abs_Qu > tol else float("inf")
    row_abs_Q = np.sum(np.abs(Q_sym), axis=1)
    per_sku = np.where(row_abs_Q > tol, np.abs(r_arr) / np.maximum(row_abs_Q, tol), np.nan)
    finite_r = per_sku[np.isfinite(per_sku)]
    margin_to_cross_median = float(np.median(finite_r)) if finite_r.size > 0 else float("inf")

    S_sign = np.sign(np.where(np.abs(Q_sym) > tol, Q_sym, 0.0))
    total_tri = float(np.trace(adj @ adj @ adj) / 6.0)
    signed_tri = float(np.trace(S_sign @ S_sign @ S_sign) / 6.0)
    n_frust = max(0.0, 0.5 * (total_tri - signed_tri)) if total_tri > 0.5 else 0.0
    frust_ratio = float(n_frust / total_tri) if total_tri > 0.5 else 0.0

    h, J_u, _ = qubo_to_ising(-r_arr, np.triu(-Q_sym, k=1))
    dr_ising = compute_dr_ising(h, J_u, eps=tol)

    return {
        "M": M,
        "n_edges": n_edges,
        "density": density,
        "n_halo_edges": n_halo,
        "n_canni_edges": n_canni,
        "f_halo": f_halo,
        "deg_mean": float(np.mean(degrees)),
        "deg_median": float(np.median(degrees)),
        "deg_std": float(np.std(degrees)),
        "deg_p90": float(np.percentile(degrees, 90)),
        "deg_max": int(np.max(degrees)) if M > 0 else 0,
        "eff_rank": eff_rank,
        "eff_rank_norm": float(eff_rank / M) if M > 0 else 0.0,
        "margin_to_cross_global": margin_to_cross_global,
        "margin_to_cross_sku_median": margin_to_cross_median,
        "n_triangles": int(round(total_tri)),
        "n_frustrated_triangles": int(round(n_frust)),
        "frustration_ratio": frust_ratio,
        "dr_ising_obj": dr_ising,
    }


def _extract_empirical_discount_grid(
    prices: np.ndarray,
    base_prices: np.ndarray,
    K: int = 4,
) -> dict[str, Any]:
    """Compute category and per-SKU empirical discount quantiles from observed POS prices."""
    p = np.asarray(prices, dtype=np.float64)
    bp = np.asarray(base_prices, dtype=np.float64)
    if p.ndim == 2:
        disc = np.clip(1.0 - p / np.maximum(bp[None, :], 1e-6), 0.0, 0.65)
    else:
        disc = np.clip(1.0 - p / np.maximum(bp, 1e-6), 0.0, 0.65)
    pos = disc[disc > 0.02]
    if pos.size < K:
        cat_grid = np.linspace(0.0, 0.30, K, dtype=np.float64)
    else:
        qs = np.linspace(0.25, 0.90, K - 1)
        vals = np.quantile(pos, qs)
        cat_grid = np.concatenate([[0.0], vals])
        for r in range(1, K):
            cat_grid[r] = min(0.65, max(cat_grid[r - 1] + 0.015, float(cat_grid[r])))

    per_sku = None
    if p.ndim == 2:
        M = p.shape[1]
        per_sku = np.tile(cat_grid[None, :], (M, 1))
        qs = np.linspace(0.25, 0.90, K - 1)
        for i in range(M):
            pi_pos = disc[:, i][disc[:, i] > 0.02]
            if pi_pos.size >= K:
                row = np.concatenate([[0.0], np.quantile(pi_pos, qs)])
                for r in range(1, K):
                    row[r] = min(0.65, max(row[r - 1] + 0.015, float(row[r])))
                per_sku[i] = row
    deltas = np.diff(cat_grid)
    ratio = float(np.max(deltas) / max(float(np.min(deltas)), 1e-9))
    return {
        "category_discounts": cat_grid,
        "per_sku_discounts": per_sku,
        "n_pos_promo_obs": int(pos.size),
        "delta_max_min_ratio": ratio,
    }


def load_dominicks_matrices(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load derived Dominick's calibration `.npz` archive and validate int64 positive UPCs."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Derived Dominick's archive not found: {path}")
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            arr = data[key]
            if "upc" in key.lower():
                arr = np.asarray(arr, dtype=np.int64)
                if arr.size > 0 and bool(np.any(arr <= 0)):
                    raise ValueError(f"Non-positive UPC in {key}: int32 overflow detected.")
            out[key] = arr
    return out


def load_dominicks_movement_csv(
    csv_path: str | Path,
    category: str = "Beer",
    n_skus: int = 60,
    min_weeks: int = 30,
) -> dict[str, Any]:
    """Stream Dominick's movement CSV (e.g. wber.csv, wcso.csv) with strict int64 UPCs.

    Filters valid movement rows (`OK == 1`, `MOVE > 0`, `QTY > 0`, `PRICE > 0`) and aggregates
    chain-level weekly log-units, prices, and promo indicators across the top `n_skus` UPCs.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dominick's movement CSV not found: {path}")

    upc_move: dict[int, float] = defaultdict(float)
    upc_weeks: dict[int, set[int]] = defaultdict(set)
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("OK", "1").strip() != "1":
                continue
            upc = int(row["UPC"])
            if upc <= 0:
                raise ValueError(f"Non-positive UPC ({upc}): int64 parsing failed.")
            move = float(row["MOVE"])
            qty = float(row.get("QTY", "1") or 1.0)
            price = float(row["PRICE"])
            if move <= 0.0 or qty <= 0.0 or price <= 0.0:
                continue
            wk = int(row["WEEK"])
            upc_move[upc] += move
            upc_weeks[upc].add(wk)

    eligible = [u for u, wks in upc_weeks.items() if len(wks) >= min_weeks]
    selected = sorted(sorted(eligible, key=lambda u: -upc_move[u])[:n_skus])
    if not selected:
        raise ValueError(f"No UPCs with >= {min_weeks} valid weeks in {path}.")
    sel_map = {u: idx for idx, u in enumerate(selected)}

    # Second pass: aggregate weekly chain totals for selected UPCs only.
    agg_units: dict[tuple[int, int], float] = defaultdict(float)
    agg_rev: dict[tuple[int, int], float] = defaultdict(float)
    agg_profit: dict[tuple[int, int], float] = defaultdict(float)
    agg_sale: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    all_weeks: set[int] = set()

    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("OK", "1").strip() != "1":
                continue
            upc = int(row["UPC"])
            if upc not in sel_map:
                continue
            move = float(row["MOVE"])
            qty = float(row.get("QTY", "1") or 1.0)
            price = float(row["PRICE"])
            if move <= 0.0 or qty <= 0.0 or price <= 0.0:
                continue
            wk = int(row["WEEK"])
            idx = sel_map[upc]
            key = (wk, idx)
            all_weeks.add(wk)
            unit_p = price / qty
            agg_units[key] += move
            agg_rev[key] += move * unit_p
            p_pct = float(row.get("PROFIT", "25") or 25.0)
            agg_profit[key] += move * unit_p * (p_pct / 100.0)
            sale_flag = 1.0 if row.get("SALE", "").strip() != "" else 0.0
            agg_sale[key][0] += sale_flag
            agg_sale[key][1] += 1.0

    weeks = sorted(all_weeks)
    T_w, M = len(weeks), len(selected)
    units_mat = np.zeros((T_w, M), dtype=np.float64)
    price_mat = np.full((T_w, M), np.nan, dtype=np.float64)
    margin_mat = np.full((T_w, M), np.nan, dtype=np.float64)
    promo_mat = np.zeros((T_w, M), dtype=np.float64)

    for ti, wk in enumerate(weeks):
        for idx in range(M):
            key = (wk, idx)
            u_val = agg_units.get(key, 0.0)
            if u_val > 0.0:
                units_mat[ti, idx] = u_val
                price_mat[ti, idx] = agg_rev[key] / u_val
                margin_mat[ti, idx] = agg_profit[key] / u_val
                s_sum, s_cnt = agg_sale[key]
                promo_mat[ti, idx] = 1.0 if (s_sum / max(s_cnt, 1.0)) > 0.25 else 0.0

    base_price = np.nanpercentile(price_mat, 80, axis=0)
    base_price = np.where(np.isfinite(base_price) & (base_price > 0.0), base_price, 2.5)
    for idx in range(M):
        miss = ~np.isfinite(price_mat[:, idx])
        price_mat[miss, idx] = base_price[idx]
    promo_mat = np.where((promo_mat > 0.5) | (price_mat < 0.95 * base_price[None, :]), 1.0, 0.0)

    base_margin = np.nanmedian(margin_mat, axis=0)
    base_margin = np.where(np.isfinite(base_margin) & (base_margin > 0.0), base_margin, 0.28 * base_price)
    wholesale_cost = np.maximum(0.1 * base_price, base_price - base_margin)
    base_units = np.maximum(np.mean(units_mat, axis=0), 1.0)

    return {
        "category": category,
        "M": M,
        "T": T_w,
        "weeks": np.asarray(weeks, dtype=np.int64),
        "sku_ids": np.asarray(selected, dtype=np.int64),
        "log_units": np.log1p(units_mat),
        "log_price": np.log(np.maximum(price_mat, 1e-3)),
        "promo": promo_mat,
        "base_units": base_units,
        "base_price": base_price,
        "base_margin": base_margin,
        "wholesale_cost": wholesale_cost,
        "empirical_grid": _extract_empirical_discount_grid(price_mat, base_price, K=4),
    }


def load_dunnhumby_breakfast(
    xlsx_path: str | Path,
    n_skus: int = 40,
) -> dict[str, Any]:
    """Load dunnhumby Breakfast at the Frat weekly POS workbook (`openpyxl` required)."""
    import openpyxl

    path = Path(xlsx_path)
    if not path.exists():
        raise FileNotFoundError(f"dunnhumby Breakfast workbook not found: {path}")

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    cat_margin = {
        "BAG SNACKS": 0.36,
        "COLD CEREAL": 0.34,
        "FROZEN PIZZA": 0.32,
        "ORAL HYGIENE PRODUCTS": 0.42,
    }
    sku_cat: dict[int, str] = {}
    ws_prod = wb["dh Products Lookup"]
    prod_rows = ws_prod.iter_rows(min_row=2, values_only=True)
    p_hdr = [str(v).strip() for v in next(prod_rows)]
    i_upc, i_cat = p_hdr.index("UPC"), p_hdr.index("CATEGORY")
    for row in prod_rows:
        if row[i_upc] is not None:
            sku_cat[int(row[i_upc])] = str(row[i_cat] or "").strip()

    ws_tx = wb["dh Transaction Data"]
    tx_rows = ws_tx.iter_rows(min_row=2, values_only=True)
    t_hdr = [str(v).strip() for v in next(tx_rows)]
    c_wk = t_hdr.index("WEEK_END_DATE")
    c_upc = t_hdr.index("UPC")
    c_units = t_hdr.index("UNITS")
    c_price = t_hdr.index("PRICE")
    c_base = t_hdr.index("BASE_PRICE")

    upc_units: dict[int, float] = defaultdict(float)
    records: list[tuple[Any, int, float, float, float]] = []
    for row in tx_rows:
        u_raw, units, price, base_p = row[c_upc], row[c_units], row[c_price], row[c_base]
        if u_raw is None or units is None or price is None or base_p is None:
            continue
        upc = int(u_raw)
        if upc not in sku_cat:
            continue
        uf, pf, bf = float(units), float(price), float(base_p)
        if uf > 0.0 and pf > 0.0 and bf > 0.0:
            upc_units[upc] += uf
            records.append((row[c_wk], upc, uf, pf, bf))
    wb.close()

    cats = sorted(set(sku_cat.values()))
    ranked = sorted(upc_units.keys(), key=lambda u: -upc_units[u])
    selected: list[int] = []
    per_cat = max(2, n_skus // max(1, len(cats)))
    for cat in cats:
        selected.extend([u for u in ranked if sku_cat[u] == cat][:per_cat])
    for u in ranked:
        if len(selected) >= n_skus:
            break
        if u not in selected:
            selected.append(u)
    selected = sorted(selected[:n_skus])
    sel_map = {u: idx for idx, u in enumerate(selected)}

    weeks = sorted({r[0] for r in records if r[1] in sel_map})
    wk_map = {w: ti for ti, w in enumerate(weeks)}
    T_w, M = len(weeks), len(selected)
    sum_u = np.zeros((T_w, M), dtype=np.float64)
    sum_p = np.zeros((T_w, M), dtype=np.float64)
    sum_b = np.zeros((T_w, M), dtype=np.float64)
    sum_pr = np.zeros((T_w, M), dtype=np.float64)
    cnt = np.zeros((T_w, M), dtype=np.float64)

    for wk, upc, uf, pf, bf in records:
        if upc not in sel_map:
            continue
        ti, idx = wk_map[wk], sel_map[upc]
        sum_u[ti, idx] += uf
        sum_p[ti, idx] += pf
        sum_b[ti, idx] += bf
        sum_pr[ti, idx] += 1.0 if pf < 0.95 * bf else 0.0
        cnt[ti, idx] += 1.0

    has = cnt > 0.0
    units_mat = np.where(has, sum_u / np.maximum(cnt, 1.0), np.nan)
    price_mat = np.where(has, sum_p / np.maximum(cnt, 1.0), np.nan)
    base_mat = np.where(has, sum_b / np.maximum(cnt, 1.0), np.nan)
    promo_mat = np.where(has, (sum_pr / np.maximum(cnt, 1.0)) > 0.25, 0.0).astype(np.float64)

    base_price = np.nanmedian(base_mat, axis=0)
    base_units = np.maximum(np.nanmean(units_mat, axis=0), 1.0)
    for idx in range(M):
        units_mat[~np.isfinite(units_mat[:, idx]), idx] = base_units[idx]
        price_mat[~np.isfinite(price_mat[:, idx]), idx] = base_price[idx]
    margin_rates = np.array([cat_margin.get(sku_cat[u], 0.35) for u in selected], dtype=np.float64)
    wholesale_cost = base_price * (1.0 - margin_rates)
    base_margin = np.maximum(0.15 * base_price, base_price - wholesale_cost)
    cat_to_id = {c: i for i, c in enumerate(cats)}
    brands = np.array([cat_to_id[sku_cat[u]] for u in selected], dtype=np.int64)

    return {
        "category": "Breakfast",
        "M": M,
        "T": T_w,
        "weeks": np.arange(T_w, dtype=np.int64),
        "sku_ids": np.asarray(selected, dtype=np.int64),
        "log_units": np.log(np.maximum(units_mat, 1e-3)),
        "log_price": np.log(np.maximum(price_mat, 1e-3)),
        "promo": promo_mat,
        "base_units": base_units,
        "base_price": base_price,
        "base_margin": base_margin,
        "wholesale_cost": wholesale_cost,
        "brands": brands,
        "empirical_grid": _extract_empirical_discount_grid(price_mat, base_price, K=4),
    }


def load_uci_online_retail(
    xlsx_path: str | Path,
    n_skus: int = 50,
    min_discount_days: int = 5,
    assumed_margin_frac: float = 0.35,
) -> dict[str, Any]:
    """Load UCI Online Retail workbook into a daily discount panel and basket BQP (`openpyxl`)."""
    import openpyxl

    path = Path(xlsx_path)
    if not path.exists():
        raise FileNotFoundError(f"UCI Online Retail workbook not found: {path}")

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows = ws.iter_rows(values_only=True)
    hdr = [str(v).strip() for v in next(rows)]
    c_inv = hdr.index("InvoiceNo")
    c_code = hdr.index("StockCode")
    c_qty = hdr.index("Quantity")
    c_dt = hdr.index("InvoiceDate")
    c_pr = hdr.index("UnitPrice")

    sku_invs: dict[str, set[str]] = defaultdict(set)
    sku_prices: dict[str, list[float]] = defaultdict(list)
    clean_rows: list[tuple[str, str, float, Any, float]] = []
    for row in rows:
        inv, code, qty, dt, pr = row[c_inv], row[c_code], row[c_qty], row[c_dt], row[c_pr]
        if inv is None or code is None or qty is None or dt is None or pr is None:
            continue
        inv_s = str(inv).strip()
        code_s = str(code).strip()
        if inv_s.startswith("C"):
            continue
        qf, pf = float(qty), float(pr)
        if qf <= 0.0 or pf < 0.5 or pf > 50.0:
            continue
        if not (len(code_s) in (5, 6) and code_s[:5].isdigit()):
            continue
        day = dt.date() if hasattr(dt, "date") else str(dt)[:10]
        clean_rows.append((inv_s, code_s, qf, day, pf))
        sku_invs[code_s].add(inv_s)
        sku_prices[code_s].append(pf)
    wb.close()

    cand_skus = sorted(sku_invs.keys(), key=lambda s: -len(sku_invs[s]))[:150]
    med_p = {s: float(np.median(sku_prices[s])) for s in cand_skus}
    disc_days: dict[str, set[Any]] = defaultdict(set)
    cand_set = set(cand_skus)
    for _, code_s, _, day, pf in clean_rows:
        if code_s in cand_set and pf < 0.95 * med_p[code_s]:
            disc_days[code_s].add(day)

    eligible = [s for s in cand_skus if len(disc_days[s]) >= min_discount_days]
    selected = sorted(eligible[:n_skus])
    M = len(selected)
    sel_map = {s: i for i, s in enumerate(selected)}

    days = sorted({r[3] for r in clean_rows if r[1] in sel_map})
    day_map = {d: i for i, d in enumerate(days)}
    qty_mat = np.zeros((len(days), M), dtype=np.float64)
    disc_cnt = np.zeros((len(days), M), dtype=np.float64)
    obs_cnt = np.zeros((len(days), M), dtype=np.float64)
    inv_items: dict[str, set[int]] = defaultdict(set)

    for inv_s, code_s, qf, day, pf in clean_rows:
        if code_s not in sel_map:
            continue
        di, si = day_map[day], sel_map[code_s]
        qty_mat[di, si] += qf
        disc_cnt[di, si] += 1.0 if pf < 0.95 * med_p[code_s] else 0.0
        obs_cnt[di, si] += 1.0
        inv_items[inv_s].add(si)

    X = ((disc_cnt / np.maximum(obs_cnt, 1.0)) > 0.10).astype(np.float64)
    Y = np.log1p(qty_mat)
    base_margin = np.array([assumed_margin_frac * med_p[s] for s in selected], dtype=np.float64)

    n_inv = max(len(inv_items), 1)
    B_mat = np.zeros((len(inv_items), M), dtype=np.float64)
    for r_idx, items in enumerate(inv_items.values()):
        for si in items:
            B_mat[r_idx, si] = 1.0
    p1 = np.mean(B_mat, axis=0)
    cov_mat = (B_mat.T @ B_mat) / float(n_inv) - np.outer(p1, p1)
    r_basket = 25.0 * base_margin * p1
    Q_basket = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            avg_m = 0.5 * (base_margin[i] + base_margin[j])
            if selected[i][:4] == selected[j][:4]:
                val = -100.0 * avg_m * (0.45 * min(p1[i], p1[j]) + max(0.0, -cov_mat[i, j]))
            elif abs(cov_mat[i, j]) > 0.0015:
                val = 250.0 * avg_m * cov_mat[i, j]
            else:
                val = 0.0
            Q_basket[i, j] = val
            Q_basket[j, i] = val

    return {
        "name": "uci_online_retail_daily",
        "stock_codes": selected,
        "M": M,
        "n_days": len(days),
        "n_invoices_active": len(inv_items),
        "X": X,
        "Y": Y,
        "base_margin": base_margin,
        "basket_bqp": {"r": r_basket, "Q": Q_basket, "A": max(1, M // 4)},
    }


def load_zenodo_perez_castillo(
    prices_csv: str | Path,
    cross_csv: str | Path,
    name: str = "SA_50",
) -> HetMultiTierInstance:
    """Load a Zenodo cross-elastic pricing instance (CT_10 / SA_50 / MA_500;
    doi:10.5281/zenodo.17204960) without pandas.
    """
    p_path, c_path = Path(prices_csv), Path(cross_csv)
    if not p_path.exists() or not c_path.exists():
        raise FileNotFoundError(f"Missing Zenodo CSV files: {p_path}, {c_path}")

    prods: dict[int, dict[int, float]] = defaultdict(dict)
    with p_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            prods[int(row["product"])][int(row["price"])] = float(row["margin_of_sales"])

    prod_ids = sorted(prods.keys())
    pid2idx = {p: i for i, p in enumerate(prod_ids)}
    M = len(prod_ids)
    K_list = [len(prods[p]) for p in prod_ids]
    K_max = max(K_list)
    margins: list[np.ndarray] = []
    m_mat = np.full((M, K_max), -1e12, dtype=np.float64)
    m_zero = np.zeros((M, K_max), dtype=np.float64)
    for i, p in enumerate(prod_ids):
        arr = np.array([prods[p][pk] for pk in sorted(prods[p].keys())], dtype=np.float64)
        margins.append(arr)
        m_mat[i, : len(arr)] = arr
        m_zero[i, : len(arr)] = arr

    ia_list: list[int] = []
    ib_list: list[int] = []
    pa_list: list[int] = []
    eff_list: list[float] = []
    with c_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            ia_list.append(pid2idx[int(row["product_A"])])
            ib_list.append(pid2idx[int(row["affected_product_B"])])
            pa_list.append(int(row["price_A"]) - 1)
            eff_list.append(float(row["affected_margin_B"]))

    W_sym = np.zeros((M, K_max, M, K_max), dtype=np.float64)
    if ia_list:
        ia_arr = np.asarray(ia_list, dtype=np.int64)
        ib_arr = np.asarray(ib_list, dtype=np.int64)
        pa_arr = np.asarray(pa_list, dtype=np.int64)
        eff_arr = np.asarray(eff_list, dtype=np.float64)
        vals = m_zero[ib_arr] * (eff_arr[:, None] / 100.0)
        np.add.at(W_sym, (ia_arr, pa_arr, ib_arr), vals)
        W_sym = W_sym + np.transpose(W_sym, (2, 3, 0, 1))

    cross_rows = list(zip(ia_list, ib_list, pa_list, eff_list))
    return HetMultiTierInstance(
        name=name,
        prod_ids=prod_ids,
        K_list=K_list,
        margins=margins,
        m_mat=m_mat,
        W_sym=W_sym,
        cross_rows=cross_rows,
    )


def load_durham_instances(
    inst_dir: str | Path,
    n_instances: int = 20,
    size_prefix: str = "100_",
) -> list[ConstrainedBQP]:
    """Load Durham / Mirkarimi (2024) non-negative cannibalization matrices into ConstrainedBQP."""
    root = Path(inst_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Durham instance directory not found: {root}")
    out: list[ConstrainedBQP] = []
    for fpath in sorted(root.glob(f"{size_prefix}*.txt"))[:n_instances]:
        C = np.loadtxt(fpath, dtype=np.float64)
        if C.ndim != 2 or C.shape[0] != C.shape[1]:
            continue
        n = C.shape[0]
        C_sym = 0.5 * (C + C.T)
        np.fill_diagonal(C_sym, 0.0)
        con = LinearConstraint("cardinality_eq", np.ones(n, dtype=np.float64), float(n // 2), "eq")
        out.append(
            ConstrainedBQP(
                r=np.zeros(n, dtype=np.float64),
                Q_upper=np.triu(-2.0 * C_sym, k=1),
                constraints=[con],
            )
        )
    return out


def generate_multitier_instance(
    M: int,
    K: int = 4,
    density: float = 0.40,
    halo_frac: float = 0.43,
    cross_strength: float = 0.45,
    kernel: str = "bilinear",
    nonadd_weight: float = 1.5,
    m_constraints: int = 0,
    seed: int = 0,
) -> MultiTierInstance:
    """Generate a single-period M-SKU, K-tier pricing instance (Sec. 4.1-4.3).

    Supports `kernel` in {"bilinear", "potts_clash", "threshold_step"} and
    `m_constraints` in {0, 3, 5} linear business rules.
    """
    if kernel not in ("bilinear", "potts_clash", "threshold_step"):
        raise ValueError(f"Unknown kernel: {kernel!r}")
    if m_constraints not in (0, 3, 5):
        raise ValueError(f"m_constraints must be 0, 3, or 5, got {m_constraints}.")

    rng = np.random.default_rng(int(seed))
    d = DEFAULT_DISCOUNTS[K].copy() if K in DEFAULT_DISCOUNTS else np.linspace(0.0, 0.35, K)

    p_reg = rng.uniform(2.5, 9.0, size=M)
    base_demand = rng.uniform(4.0, 12.0, size=M)
    cost = p_reg * rng.uniform(0.48, 0.62, size=M)
    m_reg = p_reg - cost
    b0 = rng.uniform(1.4, 2.8, size=M)

    pi = np.zeros((M, K), dtype=np.float64)
    for i in range(M):
        for k in range(K):
            p_ik = p_reg[i] * (1.0 - d[k])
            q_ik = base_demand[i] * ((1.0 - d[k]) ** (-b0[i]))
            pi[i, k] = (p_ik - cost[i]) * q_ik

    beta = np.zeros((M, M), dtype=np.float64)
    avg_own = float(np.mean(pi[:, 0]))
    avg_p = float(np.mean(p_reg))
    scale_beta = cross_strength * avg_own / (max(1.0, (M - 1) * density) * (avg_p ** 2) * 0.15)
    for i in range(M):
        for j in range(i + 1, M):
            if rng.random() < density:
                sgn = -1.0 if rng.random() < halo_frac else 1.0
                beta[i, j] = sgn * rng.uniform(0.5, 1.5) * scale_beta
                beta[j, i] = sgn * rng.uniform(0.5, 1.5) * scale_beta

    Gamma = np.zeros((M, M), dtype=np.float64)
    pair_kernels: dict[tuple[int, int], np.ndarray] = {}
    for i in range(M):
        for j in range(i + 1, M):
            if beta[i, j] != 0.0 or beta[j, i] != 0.0:
                pi[j, :] += (-beta[i, j] * m_reg[i] * p_reg[j]) * d
                pi[i, :] += (-beta[j, i] * m_reg[j] * p_reg[i]) * d
                g_ij = (beta[i, j] + beta[j, i]) * p_reg[i] * p_reg[j]
                Gamma[i, j] = g_ij
                Gamma[j, i] = g_ij
                pair_kernels[(i, j)] = g_ij * np.outer(d, d)

    is_bilinear = kernel == "bilinear"
    if not is_bilinear:
        d_thr = 0.249 if float(np.max(d)) >= 0.25 else 0.70 * float(np.max(d))
        thr_vec = (d >= d_thr).astype(np.float64)
        new_pairs: dict[tuple[int, int], np.ndarray] = {}
        for (i, j), blk in pair_kernels.items():
            scale = max(float(np.max(np.abs(blk))), 0.5)
            if kernel == "potts_clash":
                sgn = 1.0 if Gamma[i, j] < 0.0 else -1.0
                new_pairs[(i, j)] = blk + nonadd_weight * scale * sgn * np.eye(K, dtype=np.float64)
            else:
                sgn = -1.0 if Gamma[i, j] > 0.0 else 1.0
                new_pairs[(i, j)] = blk + nonadd_weight * scale * sgn * np.outer(thr_vec, thr_vec)
        pair_kernels = new_pairs
        Gamma = None

    constraints: list[DWConstraint] = []
    if m_constraints > 0:
        rng_c = np.random.default_rng(deterministic_seed(seed, M, K, m_constraints, 991))
        promo_ind = np.zeros((M, K), dtype=np.float64)
        promo_ind[:, 1:] = 1.0
        c_promo = max(2, int(round(0.45 * M)))
        constraints.append(DWConstraint("promo_cap", promo_ind.copy(), float(c_promo), "le"))

        w_bud = rng_c.uniform(1.0, 4.0, size=M)
        b_md = float(np.round(0.28 * float(np.sum(w_bud)) * float(np.max(d)), 4))
        b_md = max(b_md, float(np.max(w_bud) * d[1] * 2.0))
        constraints.append(DWConstraint("markdown_budget", w_bud[:, None] * d[None, :], b_md, "le"))

        r_deep = max(1, (2 * K) // 3)
        w_disp = rng_c.integers(1, 5, size=M).astype(np.float64)
        deep_mat = np.zeros((M, K), dtype=np.float64)
        deep_mat[:, r_deep:] = w_disp[:, None]
        u_disp = float(max(int(np.max(w_disp)), int(round(0.25 * float(np.sum(w_disp))))))
        constraints.append(DWConstraint("deep_promo_cap", deep_mat, u_disp, "le"))

        if m_constraints >= 5:
            cats = np.arange(M, dtype=np.int64) % 3
            mask0 = (cats == 0).astype(np.float64)
            cap0 = max(1, int(math.floor(0.50 * float(np.sum(mask0)))))
            constraints.append(DWConstraint("cat0_cap", mask0[:, None] * promo_ind, float(cap0), "le"))

            mask1 = (cats == 1).astype(np.float64)
            n_cat1 = int(np.sum(mask1))
            quota1 = max(1, min(n_cat1 - 1, min(c_promo - 1, int(math.floor(0.30 * n_cat1)))))
            constraints.append(DWConstraint("cat1_quota_ge", mask1[:, None] * promo_ind, float(quota1), "ge"))

    return MultiTierInstance(
        M=M,
        K=K,
        discounts=d,
        p_reg=p_reg,
        cost=cost,
        pi=pi,
        pair_kernels=pair_kernels,
        constraints=constraints,
        T=1,
        Gamma=Gamma,
        is_bilinear=is_bilinear,
        kernel=kernel,
        meta={"density": density, "halo_frac": halo_frac, "m_constraints": m_constraints, "seed": int(seed)},
    )


def generate_binary_pricing_bqp(
    n: int,
    density: float = 0.50,
    halo_frac: float = 0.45,
    m_constraints: int = 5,
    seed: int = 0,
) -> ConstrainedBQP:
    """Generate a mixed-sign binary promotion BQP with m linear retail rules (Sec. 4.3, Supp. S3)."""
    rng = np.random.default_rng(int(seed))
    r = rng.uniform(-0.5, 4.0, size=n)
    Q_upper = np.zeros((n, n), dtype=np.float64)
    scale = 2.0 / max(1.0, math.sqrt(max(1.0, n * density)))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < density:
                sgn = 1.0 if rng.random() < halo_frac else -1.0
                Q_upper[i, j] = sgn * rng.uniform(0.3, 1.5) * scale

    constraints: list[LinearConstraint] = []
    if m_constraints > 0:
        cap = max(2, int(round(0.45 * n)))
        constraints.append(LinearConstraint("promo_cap", np.ones(n), float(cap), "le"))
        if m_constraints >= 2:
            w = rng.uniform(1.0, 3.0, size=n)
            constraints.append(LinearConstraint("budget", w, float(0.42 * np.sum(w)), "le"))
        if m_constraints >= 3:
            cats = np.arange(n) % 3
            for c_id in range(min(3, m_constraints - 2)):
                mask = (cats == c_id).astype(np.float64)
                if c_id == 1:
                    constraints.append(LinearConstraint(f"cat{c_id}_ge", mask, max(1.0, math.floor(0.25 * np.sum(mask))), "ge"))
                else:
                    constraints.append(LinearConstraint(f"cat{c_id}_le", mask, max(1.0, math.floor(0.55 * np.sum(mask))), "le"))

    return ConstrainedBQP(r=r, Q_upper=Q_upper, constraints=constraints)


def generate_multiperiod_potts(
    M: int = 30,
    T: int = 4,
    K: int = 4,
    m_weekly: int = 5,
    lam_menu: float = 1.5,
    gamma_stock: float = 0.30,
    no_back_to_back: bool = True,
    monthly_promo_cap: int | None = 2,
    seed: int = 1901,
) -> MultiTierInstance:
    """Generate a coupled multi-period inhomogeneous Potts retail pricing schedule
    (Sec. 5.1-5.3, Sec. 6.4) with lag-1/lag-2 stockpiling, weighted L1 menu cost,
    weekly business rules, optional no-back-to-back bans, and 4-week monthly promo caps.
    """
    rng = np.random.default_rng(int(seed))
    disc = np.array([0.0, 0.10, 0.20, 0.30], dtype=np.float64)[:K]
    p0 = rng.uniform(2.0, 8.0, size=M)
    c0 = p0 * rng.uniform(0.55, 0.72, size=M)
    brands = np.arange(M, dtype=np.int64) % 4

    pi = np.zeros((T * M, K), dtype=np.float64)
    base_own = rng.uniform(8.0, 16.0, size=M)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=M)
    tier_prof = np.linspace(0.0, 2.35, K)
    for t in range(T):
        seas = 1.0 + 0.10 * np.sin(2.0 * np.pi * t / max(T, 4) + phase)
        for i in range(M):
            noise_k = rng.normal(0.0, 0.45, size=K)
            noise_k[0] = 0.0
            pi[t * M + i, :] = base_own[i] * seas[i] + tier_prof * rng.uniform(0.8, 1.3) + noise_k

    deg_target = min(6, M - 1)
    edge_set: dict[tuple[int, int], tuple[float, int]] = {}
    for i in range(M):
        same_b = [j for j in range(M) if j != i and brands[j] == brands[i]]
        diff_b = [j for j in range(M) if j != i and brands[j] != brands[i]]
        n_same = min(len(same_b), max(1, deg_target // 2))
        n_diff = min(len(diff_b), deg_target - n_same)
        nbs = list(rng.choice(same_b, size=n_same, replace=False)) if n_same else []
        if n_diff:
            nbs.extend(list(rng.choice(diff_b, size=n_diff, replace=False)))
        for j in nbs:
            key = (min(i, int(j)), max(i, int(j)))
            if key not in edge_set:
                w_mag = float(np.exp(rng.normal(0.15, 0.95))) * 2.4
                sgn = 1 if rng.random() < 0.48 else -1
                edge_set[key] = (w_mag, sgn)

    potts_k = np.zeros((K, K), dtype=np.float64)
    for a in range(K):
        for b in range(K):
            if a == 0 and b == 0:
                potts_k[a, b] = 0.0
            elif a == b:
                potts_k[a, b] = 1.0
            elif a > 0 and b > 0:
                potts_k[a, b] = -0.35 if abs(a - b) == 1 else -0.65
            else:
                potts_k[a, b] = -0.15

    pair_kernels: dict[tuple[int, int], np.ndarray] = {}
    for (i, j), (w_mag, sgn) in edge_set.items():
        base_blk = float(sgn) * w_mag * potts_k
        for t in range(T):
            t_mod = 1.0 + 0.08 * math.sin(2.0 * math.pi * (t + 0.3 * (i % 5)) / max(T, 4))
            pair_kernels[(t * M + i, t * M + j)] = (t_mod * base_blk).copy()

    if T > 1 and gamma_stock > 0.0:
        d_sc = disc / max(float(disc[-1]), 0.20)
        dd = np.outer(d_sc, d_sc)
        for i in range(M):
            for lag, lag_w in ((1, 1.0), (2, 0.55)):
                g_im = float(gamma_stock) * lag_w * 3.5
                for t in range(lag, T):
                    pair_kernels[((t - lag) * M + i, t * M + i)] = (-g_im * dd).copy()

    n_slots = T * M
    constraints: list[DWConstraint] = []
    w_bud = p0 / max(float(np.mean(p0)), 1e-6)
    for t in range(T):
        if m_weekly >= 1:
            tbl = np.zeros((n_slots, K), dtype=np.float64)
            tbl[t * M : (t + 1) * M, 1:] = 1.0
            constraints.append(DWConstraint(f"w{t}_promo_cap", tbl, float(max(2, int(round(0.45 * M)))), "le"))
        if m_weekly >= 2:
            tbl = np.zeros((n_slots, K), dtype=np.float64)
            tbl[t * M : (t + 1) * M, :] = w_bud[:, None] * disc[None, :]
            rhs_b = max(float(np.max(w_bud) * disc[1] * 2.0), 0.28 * float(np.sum(w_bud)) * float(disc[-1]))
            constraints.append(DWConstraint(f"w{t}_budget", tbl, float(np.round(rhs_b, 4)), "le"))
        if m_weekly >= 3:
            r_deep = max(1, (2 * K) // 3)
            tbl = np.zeros((n_slots, K), dtype=np.float64)
            tbl[t * M : (t + 1) * M, r_deep:] = 1.0
            constraints.append(DWConstraint(f"w{t}_deep_cap", tbl, float(max(1, int(round(0.25 * M)))), "le"))
        if m_weekly >= 5:
            for b_id, sense_b, frac_b in ((0, "le", 0.50), (1, "ge", 0.20)):
                tbl = np.zeros((n_slots, K), dtype=np.float64)
                mask = brands == b_id
                tbl[t * M : (t + 1) * M, 1:] = mask[:, None].astype(np.float64)
                n_b = int(np.sum(mask))
                rhs_v = float(max(1, int(math.floor(frac_b * n_b)))) if n_b > 1 else 0.0
                if sense_b == "le" or rhs_v >= 1.0:
                    constraints.append(DWConstraint(f"w{t}_brand{b_id}_{sense_b}", tbl, rhs_v, sense_b))

    if no_back_to_back and T > 1:
        for i in range(M):
            for t in range(1, T):
                tbl = np.zeros((n_slots, K), dtype=np.float64)
                tbl[(t - 1) * M + i, 1:] = 1.0
                tbl[t * M + i, 1:] = 1.0
                constraints.append(DWConstraint(f"nbb_s{i}_t{t}", tbl, 1.0, "le"))

    monthly_blocks: list[tuple[int, list[int], float]] = []
    if monthly_promo_cap is not None and T >= 3:
        for b_start in range(0, T, 4):
            wks = list(range(b_start, min(T, b_start + 4)))
            if len(wks) < 2:
                continue
            cap_v = float(min(monthly_promo_cap, len(wks) - 1))
            for i in range(M):
                tbl = np.zeros((n_slots, K), dtype=np.float64)
                for wk in wks:
                    tbl[wk * M + i, 1:] = 1.0
                constraints.append(DWConstraint(f"mcap_s{i}_b{b_start}", tbl, cap_v, "le"))
                monthly_blocks.append((i, wks, cap_v))

    return MultiTierInstance(
        M=M,
        K=K,
        discounts=disc,
        p_reg=p0,
        cost=c0,
        pi=pi,
        pair_kernels=pair_kernels,
        constraints=constraints,
        T=T,
        lam_menu=float(lam_menu),
        no_back_to_back=no_back_to_back,
        monthly_blocks=monthly_blocks,
        is_bilinear=False,
        kernel="potts_multiperiod",
        brands=brands,
        meta={"gamma_stock": float(gamma_stock), "m_weekly": m_weekly, "seed": int(seed)},
    )


def generate_fixed_frob_rank_sweep(
    M: int = 8,
    K: int = 8,
    density: float = 0.65,
    halo_frac: float = 0.43,
    m_constraints: int = 0,
    seed: int = 0,
) -> dict[int, MultiTierInstance]:
    """Generate a matched family of K-1 instances across centered ranks r = 1..K-1 with
    strictly identical centered Frobenius norms ||P_tilde_ij^(r)||_F, univariate margins pi,
    and linear business constraints (Sec. 4.2; Online Supplement S2.5).
    """
    from .polyhedral import centered_orthonormal_basis, project_instance_centered_rank

    base = generate_multitier_instance(
        M=M,
        K=K,
        density=density,
        halo_frac=halo_frac,
        kernel="potts_clash",
        m_constraints=m_constraints,
        seed=seed,
    )
    U_basis = centered_orthonormal_basis(base.discounts)
    return {r: project_instance_centered_rank(base, U_basis, r) for r in range(1, K)}
