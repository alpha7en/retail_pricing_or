# retail_pricing_or

[![DOI](https://zenodo.org/badge/1488262065.svg)](https://doi.org/10.5281/zenodo.24971492)

Replication package and Python library (`retail_pricing_or`) for *"Exact Persistence, Polyhedral Crossover, and Windowed Matheuristics for Multi-Period Retail Pricing with Signed Cross-Elasticities"* (P. Chuklanov, 2026).

The repository implements the unary Domain-Wall (DW) formulation for multi-level, multi-period retail pricing under signed cross-product elasticities (cannibalization and halo), guarded floor-capacity Lagrangian `QPBO-P` persistence preprocessing (`0` errors across `246,973` certified binary fixings and `5,840` verification checks), sparse intra-SKU `Temporal RLT-1` lifting, single-threaded `HiGHS` pairwise simplotope (`OH-McC`, `Stair-0`, `Stair-1`) and `Clarabel` DW semidefinite (`SDP`, `SDP+TRI`, dual-valid `QCR`, `Eigen-OA`) relaxations, and context-preserving `CT`/`CT2D` Fix-and-Optimize and slack-free `Adaptive AL-Window` matheuristics with exact boundary transfer.

## Quick start

```bash
pip install -e ".[experiments,test]"
```

All paper tables, figures, and analytical checks run directly from the repository root with `python -I` in seconds (reading only the shipped aggregate outputs in `data/runs/`):

```bash
python -I experiments/checks/theorem1_counterexamples.py
python -I experiments/tables/table02_persistence.py
python -I experiments/figures/fig04_polyhedral.py
```

Direct library usage on a 4-SKU signed promotion BQP ($`Q_{ij} < 0`$ cannibalization, $`Q_{ij} > 0`$ halo) subject to a cardinality cap $`\sum_{i=1}^{4} x_i \le 2`$:

```python
import numpy as np
from retail_pricing_or import ConstrainedBQP, LinearConstraint, guarded_lagrangian_probe

r = np.array([5.0, 4.0, 1.0, 0.5])
Q_upper = np.array([
    [0.0,  2.0, -1.5, -0.5],
    [0.0,  0.0, -1.0,  0.5],
    [0.0,  0.0,  0.0, -0.8],
    [0.0,  0.0,  0.0,  0.0],
])
bqp = ConstrainedBQP(
    r=r,
    Q_upper=Q_upper,
    constraints=[LinearConstraint("cap", np.ones(4), 2.0, "le")],
)
A_le, b_le = bqp.standard_le_matrix()
res = guarded_lagrangian_probe(
    c_obj=bqp.c_min,
    W_obj=bqp.W_min_upper,
    const_obj=0.0,
    A_le=A_le,
    b_le=b_le,
    incumbent_x=np.array([1, 1, 0, 0]),
)
# res["fixed"]   -> {0: 1, 1: 1, 2: 0, 3: 0}  (4/4 certified zero-error fixings)
# -res["dual_lb"] -> 11.0                    (matches bqp.eval_profit([1, 1, 0, 0]) == 11.0)
```

## Model and conventions

- **Indexing and price ladders (Sec. 3.1):** $`M`$ SKUs indexed $`i \in \{1,\dots,M\}`$ over $`T \ge 1`$ weeks $`t \in \{1,\dots,T\}`$ choose a discrete tier $`k_{i,t} \in \{0,\dots,K-1\}`$ along a strictly decreasing ladder $`p_{i,0} > p_{i,1} > \dots > p_{i,K-1} > 0`$ with discount depths $`d_{i,k} = 1 - p_{i,k}/p_{i,0}`$, increments $`\Delta_{i,r} = d_{i,r} - d_{i,r-1} > 0`$, and price steps $`\Delta^p_{i,r} = p_{i,r-1} - p_{i,r} > 0`$. Code arrays use 0-based indices.
- **Category profit and energy sign convention (Eq. (1), Remark 1):** Profit maximization $`\Pi(z)`$ (or binary $`F(x) = r^\top x + \sum_{i<j} Q_{ij} x_i x_j`$ with $`Q_{ij} < 0`$ cannibalization and $`Q_{ij} > 0`$ halo) maps to binary minimization energy $`E_0 = -\Pi`$ ($`E_0(x) = \mathrm{const}_0 + c^\top x + \sum_{i<j} W_{ij} x_i x_j`$, $`W_{ij} = -Q_{ij}`$). Under binary BQP, pure halo ($`Q_{ij} \ge 0`$) is submodular ($`W_{ij} \le 0`$); under bilinear multi-level DW pricing, pure cannibalization ($`\gamma_{ij} \ge 0`$) is submodular ($`W^{\mathrm{DW}}_{(i,r),(j,s)} = -\gamma_{ij}\Delta_r\Delta_s \le 0`$).
- **Domain-Wall bijection (Eq. (2), Prop. 1):** Unary variables $`u_{i,t,r} = \mathbf{1}[k_{i,t} \ge r] \in \{0,1\}`$ ($`r = 1,\dots,K-1`$) satisfy $`1 \ge u_{i,t,1} \ge \dots \ge u_{i,t,K-1} \ge 0`$ and $`z_{i,t} = e_0 + A_K u_{i,t}`$ with $`N_{\mathrm{DW}} = M T (K-1)`$ binary variables and submodular chain penalty $`C_{\mathrm{dw}} P_{\mathrm{DW}}(u)`$. Any separable constraint lifts without slack variables via Abel summation.
- **Guarded Lagrangian persistence (Lemma 1, Theorem 1, Remark 2, Theorem 2):** Every arc capacity $`c_{uv} \ge 0`$ in the symmetrized roof-duality network is floored to $`\lfloor S_{\mathrm{cap}} c_{uv} \rfloor`$ ($`S_{\mathrm{cap}} \in 2\mathbb{Z}_{>0}`$), certifying $`\underline{L}_{\mathrm{QPBO}}^{(S_{\mathrm{cap}})}(\lambda \mid \sigma) \le L_{\mathrm{QPBO}}(\lambda \mid \sigma)`$. Variable $`x_i`$ is fixed to $`1 - b_0`$ only via strict opposite-branch probing ($`\underline{L}_{\mathrm{QPBO}}^{(S_{\mathrm{cap}})}(\lambda \mid \sigma \cup \{x_i = b_0\}) > E_{\mathrm{UB}} + \varepsilon_{\mathrm{fp}}`$) with feasible $`x^{\mathrm{inc}}`$ and $`\lambda \ge 0`$; raw floored residual labels are never copied directly. Under pure halo with a budget constraint, single-multiplier `QPBO-P` hits an irreducible duality-gap no-go zone closed by first-level `RLT-1` cuts.
- **Centered interaction rank and polyhedral crossover (Sec. 4, Supp. S2):** For a pairwise kernel $`P \in \mathbb{R}^{K \times K}`$, projecting onto $`\mathbf{1}_K^\perp`$ gives $`\tilde{P} = H_K P H_K`$ ($`H_K = I_K - \frac{1}{K}\mathbf{1}_K\mathbf{1}_K^\top`$) with centered rank $`\mathrm{rank}_{\mathrm{cent}}(P) = \mathrm{rank}(\tilde{P})`$ and DW oscillation amplification:

$$
\rho_{\mathrm{osc}}(r) = \frac{\lVert A_K^\top P^{(r)} A_K \rVert_F}{\lVert P^{(r)} \rVert_F}, \qquad \rho_{\mathrm{osc}}(1) = \frac{12}{K(K+1)}, \qquad \rho_{\mathrm{osc}}(K-1) = \sqrt{\frac{6K - 8}{K - 1}}.
$$

- **Multi-period submodularity and sparse lifting (Theorem 3, Propositions 2–3):** Irregular weighted $`L_1`$ menu costs satisfy $`|p_{i,k_{i,t}} - p_{i,k_{i,t-1}}| \equiv \sum_{r=1}^{K-1} \Delta^p_{i,r}(u_{i,t,r} + u_{i,t-1,r} - 2 u_{i,t,r} u_{i,t-1,r})`$, remaining strictly submodular in DW coordinates. Under no-back-to-back bans, `NBB-DW` eliminates the quadratic cross-term exactly; under monthly caps, sparse intra-SKU `Temporal RLT-1` requires $`O(M T^2 K^2)`$ lifted pairs instead of $`\Theta(M^2 T^2 K^2)`$.
- **Exact boundary transfer and CPU timing protocol (Sec. 6.1, Supp. S1):** Active windows $`\mathcal{W}_k`$ fold frozen assignments $`u_{\mathcal{F}_k}`$ exactly into $`c^{\mathrm{eff}}`$, Ising fields $`h^{\mathrm{eff}}`$, and residual budgets $`b_{\mathrm{rem}} = \tilde{b} - A_{\mathcal{F}_k} u_{\mathcal{F}_k}`$ ($`< 10^{-12}`$ discrepancy). All benchmarks run single-threaded (`OMP_NUM_THREADS=1`, `HiGHS` `threads=1`) with all preprocessing charged inside total wall-clock time $`t_{\mathrm{total}} = t_{\mathrm{prep}} + t_{\mathrm{solve}}`$, and pairwise contrasts evaluated by exact two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction ($`p_{\mathrm{Holm}}`$).

## Repository map

| Path | Contents |
|---|---|
| `retail_pricing_or/domain_wall.py` | `ConstrainedBQP`, `LinearConstraint`, `DWConstraint`, DW bijection $`A_K`$, slack-free constraint lifting, adaptive $`C_{\mathrm{dw}}(\lambda)`$, weighted $`L_1`$ menu terms, Ising conversion, $`\mathrm{DR}_{\mathrm{Ising}}`$, exact brute-force check (Sec. 3.1, 3.4, 5.1; Prop. 1, Thm. 3) |
| `retail_pricing_or/persistence.py` | Floor-capacity symmetrized roof-duality max-flow, cutting-plane bundle dual solver, guarded Lagrangian `QPBO-P` probing, pure-halo no-go diagnostics, `NBB-DW` and sparse `Temporal RLT-1` strong branching (Sec. 3.4, 5.2–5.3; Lem. 1, Thm. 1–2, Prop. 2–3, Alg. 1) |
| `retail_pricing_or/polyhedral.py` | Centered kernel $`\tilde{P} = H_K P H_K`$, $`\mathrm{rank}_{\mathrm{cent}}(P)`$, $`\rho_{\mathrm{osc}}(r)`$, single-threaded `HiGHS` `OH-McC`/`Stair-0`/`Stair-1`/Compact Bilinear, `Clarabel`/`cvxpy` DW `SDP` and `SDP+TRI`, dual-valid `QCR` (`SDP+RR`) and `Eigen-OA` (Sec. 4; Supp. S2–S3) |
| `retail_pricing_or/windowed.py` | `CT`/`CT2D` window selector (tabu decay $`\rho = 0.80`$), exact boundary transfer ($`c^{\mathrm{eff}}, h^{\mathrm{eff}}, b_{\mathrm{rem}}`$), `FO-HiGHS`, slack-free `Adaptive AL-Window` (Hestenes–Powell + `SA`/`dSB`/`Noisy20` with $`\mathrm{DR}_{q20} \le 20`$), `Global_Tabu`, `Global_Discrete_SA` (Sec. 6; Alg. 2) |
| `retail_pricing_or/instances.py` | POS/benchmark loaders (Dominick's, dunnhumby, UCI, Zenodo `CT_10`/`SA_50`/`MA_500`, Durham), fixed-$`\lVert P \rVert_F`$ rank-sweep and Potts/threshold/multi-period generators, two-sided Wilcoxon + Holm–Bonferroni statistics |
| `data/derived/dominicks_matrices.npz` | Derived numerical Ridge cross-price and margin matrices for Dominick's Beer (`M = 50, 75, 100`; zero raw POS rows; `CC BY-NC 4.0`) |
| `data/runs/` | Canonical JSON/JSONL outputs for all six benchmark groups (`persistence_audit/`, `empirical_pos/`, `polyhedral_crossover/`, `multiperiod_rlt1/`, `windowed_tournament/`, `summary/`), SHA-256 `manifest.json`, and hardware/environment notes in `MACHINE.md` |
| `experiments/fetch_data.py`, `experiments/run_benchmark.py` | Upstream dataset retrieval/checksum verification into gitignored `data/raw/` and benchmark suite runner (`--suite ...`, `--smoke`) |
| `experiments/checks/` | Executable numerical verifications of Lemma 1, Theorems 1–3, Counterexamples 1A–1E, Propositions 1–3, $`\rho_{\mathrm{osc}}(r)`$, exact boundary transfer, and `data/runs/` archive invariants |
| `experiments/tables/`, `experiments/figures/` | Read-only scripts reproducing Tables 1–5, Tables S1–S4, Figs. 1–10, and Figs. S1–S2 directly from `data/runs/` |
| `tests/` | Compact invariant `pytest` suite (`test_domain_wall.py`, `test_persistence.py`, `test_polyhedral.py`, `test_windowed.py`, `test_reproducibility.py`) |

## Reproducing the paper

All scripts under `experiments/tables/` and `experiments/figures/` read only `data/runs/` (override the input directory with `RUNS=<dir>`) and execute in seconds. Table scripts print formatted ASCII tables to stdout and accept `--latex` for `booktabs` LaTeX output. Figure scripts emit vector PDFs into `experiments/figures/out/` (`--out-dir` optional; `23` main-text panels + `3` Online Supplement panels). Recorded full-suite compute times below reflect single-threaded Apple M4 execution (`~4.10 h` total across shipped suites; see `data/runs/MACHINE.md`).

### Analytical checks and archive invariants

| Paper item | Verification scope | Command (`python -I ...`) |
|---|---|---|
| Lemma 1, Theorem 1, Remark 2, Ex. 1A–1E (Sec. 3.4, App. B, Supp. S2.1) | Floor-capacity bound, strict probing, batch simultaneity, all 5 adversarial guard counterexamples | `experiments/checks/theorem1_counterexamples.py` |
| Theorem 2 (Sec. 3.4, Supp. S2.2) | Homogeneous $`K_n`$ gap $`G_{\mathrm{Lag}}(A) = \frac{A(n-A)}{2}\bar{Q}`$, No-Go Zone $`[\lambda_{\mathrm{low}}, \lambda_{\mathrm{high}}]`$, Padberg invariance, `RLT-1` closure | `experiments/checks/theorem2_pure_halo.py` |
| Theorem 3, Propositions 1–3, Sec. 4, Sec. 6.1 (Supp. S2.3–S2.5) | Irregular weighted $`L_1`$ submodularity, `NBB-DW`, sparse `Temporal RLT-1` $`O(M T^2 K^2)`$, $`\rho_{\mathrm{osc}}(r)`$, boundary transfer $`< 10^{-12}`$ | `experiments/checks/multiperiod_and_rank_identities.py` |
| Global audit invariants (Tables 2, S1–S4, Supp. S1) | `manifest.json` SHA-256 checksums, $`p_{\mathrm{err}} = 0`$ across `246,973` bits / `5,840` checks, $`\mathrm{DR}_{q20} \le 20`$, `0` dual/budget violations | `experiments/checks/archive_invariants.py` |

### Main-text and Online Supplement tables

| Paper item | Source directory in `data/runs/` | Recorded suite time | Reproduction command (`python -I ...`) |
|---|---|---|---|
| Table 1 (Sec. 2) | — (literature positioning matrix) | — | `experiments/tables/table01_related_work.py` |
| Table 2 (Sec. 3.4) | `persistence_audit/`, `summary/` | `118.9 s` (+ sweeps) | `experiments/tables/table02_persistence.py` |
| Table 3 (Sec. 4.1–4.2) | `polyhedral_crossover/` | `5,787.5 s` | `experiments/tables/table03_polyhedral.py` |
| Table 4 (Sec. 5–6) | `multiperiod_rlt1/`, `windowed_tournament/` | `5,177.6 s` / `3,193.1 s` | `experiments/tables/table04_multiperiod_tournament.py` |
| Table 5 (Sec. 7.1) | `empirical_pos/`, `windowed_tournament/` | `472.5 s` / `3,193.1 s` | `experiments/tables/table05_external_benchmark.py` |
| Table S1 (Supp. S4) | `persistence_audit/`, `summary/` | (above) | `experiments/tables/tableS1_persistence_ledger.py` |
| Table S2 (Supp. S4) | `polyhedral_crossover/` | (above) | `experiments/tables/tableS2_polyhedral_extended.py` |
| Table S3 (Supp. S3–S4) | `persistence_audit/`, `polyhedral_crossover/` | (above) | `experiments/tables/tableS3_qcr_eigen_oa.py` |
| Table S4 (Supp. S4) | `multiperiod_rlt1/`, `windowed_tournament/` | (above) | `experiments/tables/tableS4_tournament_full.py` |

### Main-text and Online Supplement figures

| Paper item | Panels emitted to `experiments/figures/out/` | Source in `data/runs/` | Reproduction command (`python -I ...`) |
|---|---|---|---|
| Fig. 1 (Sec. 1) | `fig01_pipeline.pdf` (`1` panel) | — (algorithmic diagram) | `experiments/figures/fig01_pipeline.py` |
| Fig. 2 (Sec. 3.2–3.5) | `fig02{a..d}_*.pdf` (`4` panels) | `empirical_pos/`, `persistence_audit/`, `summary/` | `experiments/figures/fig02_halo_persistence.py` |
| Fig. 3 (Sec. 3.4) | `fig03{a,b}_*.pdf` (`2` panels) | `persistence_audit/` | `experiments/figures/fig03_signed_mechanisms.py` |
| Fig. 4 (Sec. 4.1–4.3) | `fig04{a..d}_*.pdf` (`4` panels) | `polyhedral_crossover/` | `experiments/figures/fig04_polyhedral.py` |
| Fig. 5 (Sec. 5.1–5.2) | `fig05_dw_nbb_mechanism.pdf` (`1` panel) | — (structural diagram) | `experiments/figures/fig05_dw_nbb_mechanism.py` |
| Fig. 6 (Sec. 5.2–5.3) | `fig06{a,b}_*.pdf` (`2` panels) | `multiperiod_rlt1/` | `experiments/figures/fig06_multiperiod.py` |
| Fig. 7 (Sec. 6.1) | `fig07{a,b}_*.pdf` (`2` panels) | — (structural diagram) | `experiments/figures/fig07_ct2d_mechanism.py` |
| Fig. 8 (Sec. 6.2–6.4) | `fig08{a..d}_*.pdf` (`4` panels) | `windowed_tournament/` | `experiments/figures/fig08_windowed.py` |
| Fig. 9 (Sec. 7.1) | `fig09{a,b}_*.pdf` (`2` panels) | `empirical_pos/`, `windowed_tournament/` | `experiments/figures/fig09_external_benchmark.py` |
| Fig. 10 (Sec. 7.2) | `fig10_decision_map.pdf` (`1` panel) | — (decision map) | `experiments/figures/fig10_decision_map.py` |
| Fig. S1 (Supp. S3) | `figS1_*.pdf` (`1` panel) | `persistence_audit/`, `polyhedral_crossover/` | `experiments/figures/figS1_qcr_rehab.py` |
| Fig. S2 (Supp. S5) | `figS2{a,b}_*.pdf` (`2` panels) | `multiperiod_rlt1/`, `windowed_tournament/`, `empirical_pos/` | `experiments/figures/figS2_hardware_portability.py` |

### Regenerating benchmark runs from upstream datasets

To inspect upstream dataset download instructions/checksums or run a quick end-to-end solver smoke benchmark (full hardware and single-thread timing details appear in `data/runs/MACHINE.md`):

```bash
python -I experiments/fetch_data.py --help
python -I experiments/run_benchmark.py --suite all --smoke
```

Available `--suite` targets: `persistence`, `polyhedral`, `multiperiod`, `windowed`, `external`, `all`.

## Verification and tests

Run all four theorem/archive verification scripts and the full unit-test suite:

```bash
python -I experiments/checks/theorem1_counterexamples.py
python -I experiments/checks/theorem2_pure_halo.py
python -I experiments/checks/multiperiod_and_rank_identities.py
python -I experiments/checks/archive_invariants.py
pytest tests/
```

## Citing

Please cite the accompanying paper:

> P. Chuklanov, "Exact Persistence, Polyhedral Crossover, and Windowed Matheuristics for Multi-Period Retail Pricing with Signed Cross-Elasticities," 2026.

For the software and derived data package itself, cite `retail_pricing_or` `1.0.0` (2026), [doi:10.5281/zenodo.24971494](https://doi.org/10.5281/zenodo.24971494) (version `1.0.0`) or [doi:10.5281/zenodo.24971492](https://doi.org/10.5281/zenodo.24971492) (all versions), also available at `https://github.com/alpha7en/retail_pricing_or`. Machine-readable citation metadata is provided in `CITATION.cff` and `.zenodo.json`.

## License

Source code (`retail_pricing_or/`, `experiments/`, `tests/`) is licensed under the **MIT License** (`LICENSE`). Derived numerical matrices and empirical benchmark outputs under `data/` are licensed under **CC BY-NC 4.0** (`data/LICENSE`) to honor upstream academic/non-commercial terms on the Dominick's Finer Foods and dunnhumby source panels. Full primary-source license audits for all five datasets and nine software libraries are documented in `THIRD_PARTY.md`.
