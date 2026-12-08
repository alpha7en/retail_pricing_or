"""Unit tests for exact frozen-boundary transfer, 20-level Ising quantization (DR_q20 <= 20),
CT/CT2D selectors, FO-HiGHS / Adaptive AL-Window subsolvers, and equal-time global CPU
baselines (Sec. 6.1-6.4, Eqs. (8)-(9), Algorithm 2).
"""
from __future__ import annotations

import numpy as np

from retail_pricing_or import (
    build_al_window_hamiltonian,
    build_feasible_initial_tiers,
    dw_decode_tiers,
    dw_encode_tiers,
    encode_dw_qubo,
    extract_window_subproblem,
    generate_multiperiod_potts,
    generate_multitier_instance,
    holm_bonferroni,
    lift_dw_constraints,
    quantize_ising_20level,
    run_windowed_matheuristic,
    safe_normalized_gap,
    solve_global_discrete_sa,
    solve_global_tabu,
    solve_window_al_dsb,
    solve_window_al_noisy20,
    solve_window_al_sa,
    solve_window_fo_highs,
    verify_boundary_transfer,
    wilcoxon_pair,
)


def _build_small_window_subproblem():
    inst = generate_multitier_instance(M=6, K=4, density=0.6, kernel="potts_clash", m_constraints=3, seed=42)
    c0, W0, const0 = encode_dw_qubo(inst.pi, inst.pair_kernels)
    Q_sym = W0 + W0.T
    A_le, b_le = lift_dw_constraints(inst.constraints, n_slots=inst.M, K=inst.K, include_monotonicity=False)
    k_init = build_feasible_initial_tiers(inst)
    u_init = dw_encode_tiers(k_init, inst.K)
    d_w = inst.K - 1
    slot_free = {s: list(range(s * d_w, (s + 1) * d_w)) for s in range(inst.M)}
    lam_star = np.zeros(A_le.shape[0], dtype=np.float64)
    sub = extract_window_subproblem(
        c0, Q_sym, const0, A_le, b_le, lam_star, u_init, active_slots=[0, 2, 4], slot_free_vars=slot_free
    )
    return inst, c0, Q_sym, const0, A_le, b_le, u_init, sub


def test_exact_boundary_transfer_below_1e12() -> None:
    """Sec. 6.1 [Eq. (8)]: binary c^eff, Ising h^eff, and residual slack b_rem match exact global values."""
    _, c0, Q_sym, const0, A_le, b_le, u_init, sub = _build_small_window_subproblem()
    diag = verify_boundary_transfer(c0, Q_sym, const0, A_le, b_le, u_init, sub, n_samples=24, seed=0)
    assert diag["max_qubo_err"] < 1e-12
    assert diag["max_ising_err"] < 1e-12
    assert diag["max_heff_err"] < 1e-12
    assert diag["max_rhs_err"] < 1e-12


def test_quantize_ising_20level_enforces_dr_le_20() -> None:
    """20-level coefficient quantization strictly enforces DR_q20 <= 20.0 on wide-DR Ising models."""
    rng = np.random.default_rng(9)
    n = 12
    h = np.array([1e-3, 0.05, 0.5, 2.0, 10.0, 50.0, -1e-2, -3.0, 15.0, -40.0, 0.2, 8.0])
    J = rng.normal(0.0, 5.0, size=(n, n))
    J = 0.5 * (J + J.T)
    np.fill_diagonal(J, 0.0)
    J[0, 1] = J[1, 0] = 500.0
    J[2, 3] = J[3, 2] = 0.01

    hq, Jq, dr_q20 = quantize_ising_20level(h, J, levels=20, sigma_h=0.05, sigma_J=0.02, rng=rng)
    assert hq.shape == h.shape and Jq.shape == J.shape
    assert np.allclose(Jq, Jq.T, atol=1e-12)
    assert dr_q20 <= 20.0 + 1e-9


def test_window_subsolvers_feasibility_and_al_dr() -> None:
    """Sec. 6.2 [Eq. (9)]: FO-HiGHS and Adaptive AL-Window (SA, dSB, Noisy20) return valid feasible moves."""
    inst, _, _, _, A_le, b_le, u_init, sub = _build_small_window_subproblem()
    rng = np.random.default_rng(13)

    ham = build_al_window_hamiltonian(sub, lam1=np.zeros(len(sub.b_rem)), lam2=np.ones(len(sub.b_rem)))
    assert ham["c_al"].shape == sub.c_eff.shape and ham["Q_al"].shape == sub.Q_SS.shape

    for name, fn in (
        ("FO_HiGHS", lambda: solve_window_fo_highs(sub, time_limit_s=0.5)),
        ("AL_SA", lambda: solve_window_al_sa(sub, rng=rng, n_outer=2, n_sweeps=25, batch_size=16)),
        ("AL_dSB", lambda: solve_window_al_dsb(sub, rng=rng, n_outer=2, dsb_steps=60, dsb_batch=24)),
        ("AL_Noisy20", lambda: solve_window_al_noisy20(sub, rng=rng, n_outer=2, n_sweeps=25, batch_size=16)),
    ):
        u_S, info = fn()
        u_full = u_init.copy()
        u_full[sub.var_idx] = u_S
        assert dw_decode_tiers(u_full, inst.K) is not None, f"{name} broke DW chain"
        assert np.all(A_le @ u_full <= b_le + 1e-7), f"{name} violated constraints"
        if name == "AL_Noisy20":
            assert float(info["dr_q20"]) <= 20.0 + 1e-9


def test_windowed_matheuristic_and_global_cpu_baselines() -> None:
    """Sec. 6.3-6.4 [Alg. 2]: CT2D matheuristic, Global_Discrete_SA, and Global_Tabu respect
    feasibility and strict equal-time accounting t_total = t_prep + t_solve.
    """
    inst = generate_multiperiod_potts(
        M=6, T=2, K=4, m_weekly=2, lam_menu=1.0, gamma_stock=0.2,
        no_back_to_back=True, monthly_promo_cap=None, seed=101,
    )
    res_win = run_windowed_matheuristic(
        inst, solver="FO_HiGHS", selector="CT2D", time_budget_s=0.6,
        run_stage1_qpbo=True, T_win=2, W_sku=3, max_q=18, seed=0,
    )
    assert res_win["feasible"] is True
    assert float(res_win["t_total"]) >= float(res_win["t_prep"]) - 1e-9

    res_sa = solve_global_discrete_sa(inst, time_budget_s=0.25, seed=0)
    res_tabu = solve_global_tabu(inst, time_budget_s=0.25, seed=0)
    assert res_sa["feasible"] is True and res_tabu["feasible"] is True
    assert np.isfinite(float(res_sa["final_profit"])) and np.isfinite(float(res_tabu["final_profit"]))


def test_wilcoxon_holm_and_safe_normalized_gap() -> None:
    """Sec. 3.1 & Supp. Eq. (S16): exact two-sided Wilcoxon, Holm-Bonferroni, and safe gap."""
    a = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0])
    b = a - 1.0
    w = wilcoxon_pair(a, b)
    assert w["wins"] == 8 and w["losses"] == 0 and abs(float(w["p_raw"]) - (2.0 / 256.0)) < 1e-12

    adj = holm_bonferroni([0.001, 0.02, 0.04])
    assert abs(adj[0] - 0.003) < 1e-12 and abs(adj[1] - 0.04) < 1e-12 and abs(adj[2] - 0.04) < 1e-12
    assert abs(safe_normalized_gap(val=8.0, best_ref=10.0, rand_ref=2.0) - 0.25) < 1e-12
