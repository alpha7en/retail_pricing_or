# Machine of the shipped runs

All benchmark suites in `data/runs/` were executed on an Apple M4 CPU (`arm64`) under single-threaded deterministic execution (`OMP_NUM_THREADS=1`, single BLAS/Rayon worker threads, and `threads=1` in `HiGHS`). In every equal-time tournament, all preprocessing overhead ($`t_{\mathrm{QPBO}}`$, `NBB-DW`/`Temporal RLT-1` setup, and SDP/QCR dual extraction) is deducted strictly from the total wall-clock budget ($`t_{\mathrm{total}} = t_{\mathrm{prep}} + t_{\mathrm{solve}}`$).

## Software stack (Online Supplement Table S1.1)

| Package / Solver | Version | Role in computational pipeline |
|---|---|---|
| `Python` | `3.11.9` | Core orchestration and benchmark runtime (`arm64`) |
| `NumPy` | `2.4.6` | Dense matrix algebra, Ising conversions, random-seed control |
| `SciPy` | `1.17.1` | Sparse matrices, exact two-sided Wilcoxon tests, regression fits |
| `HiGHS` (`highspy`) | `1.16.0` | Single-threaded LP/MILP (`Stair-0/1`, `RLT-1`, `FO_HiGHS`, exact proofs) |
| `Clarabel` | `0.11.1` | Interior-point conic solver for DW `SDP`, `SDP+TRI`, and `QCR` |
| `cvxpy` | `1.9.4` | Conic modeling interface for `Clarabel` SDP relaxations |
| `dimod` | `0.12.23` | Binary quadratic model (BQM) and Ising representation utilities |
| `neal` | `0.6.0` | Simulated annealing kernel for `AL_SA` and `Noisy20_SA` subproblems |
| `minorminer` | `0.2.23` | Heuristic minor embedding onto Pegasus `P16` and Zephyr `Z15` |

## Shipped benchmark suites

Total recorded compute wall-clock time across the shipped single-threaded runs is approximately `14,750 s` (`4.10 h`), excluding initial multi-encoding and binary BQP anytime sweeps summarized in `persistence_audit/`.

| Suite (`data/runs/`) | Paper scope | Recorded wall time | Primary files |
|---|---|---|---|
| `persistence_audit/` | Sec. 3, Table 2, Table S1: guarded Lagrangian `QPBO-P` zero-error audit ($`246{,}973`$ bits, $`5{,}840`$ checks, $`p_{\mathrm{err}} = 0`$), pure-halo Theorem 2 & DW ablations, multi-encoding bridge & binary BQP anytime sweeps | `118.9 s` (+ sweeps) | `summary.json`, `lagrangian_qpbo.json`, `multi_encoding_bridge.jsonl`, `binary_bqp_anytime.jsonl` |
| `empirical_pos/` | Sec. 3.2, Fig. 2, Sec. 7.1, Table 5, Fig. 9, Fig. S2b: empirical halo fractions $`f_{\mathrm{halo}}`$ across Dominick's (Beer, Canned Soup, Orange Juice, Canned Tuna), dunnhumby Breakfast at the Frat, UCI Online Retail, and Perez-Castillo (Zenodo) | `472.5 s` | `pos_structure.json`, `multicat_and_zenodo.json` |
| `polyhedral_crossover/` | Sec. 4, Table 3, Tables S2–S3, Fig. 4, Fig. S1: $`K = 8`$ polyhedral hierarchy, centered-rank crossover ($`r^* = 2.84 / 2.36`$), `QCR + Eigen-OA` rehabilitation, `HiGHS` wall, Durham $`C_{100}`$ certification | `5,787.5 s` | `frontiers.json`, `rank_crossover_and_rlt1.json`, `k8_and_qcr_summary.json`, `k8_and_qcr_runs.jsonl` |
| `multiperiod_rlt1/` | Sec. 5, Table 4 (Panel A), Table S4, Fig. 6, Fig. S2: multi-period `NBB-DW`, irregular POS ladders, `Temporal RLT-1` ($`86.10\%`$ vs. $`30.97\%`$), `P16`/`Z15` minor embedding | `5,177.6 s` | `joint_model.json`, `rlt1_shields.json`, `nbb_and_rlt1_summary.json` |
| `windowed_tournament/` | Sec. 6–7, Table 4 (Panel B), Table 5, Table S4, Figs. 8–9: single-period & 2D spatiotemporal (`CT`/`CT2D`) windowed matheuristics, `FO_HiGHS` vs. `AL_SA`/`AL_dSB`/`Noisy20_SA` vs. `Global_Tabu`/`Global_Discrete_SA`, `MA_500` constrained & unconstrained | `3,193.1 s` | `single_period_windows.json`, `anytime_and_ablation.json`, `spatiotemporal_and_external.json` |
| `summary/` | Consolidated statistical tests (two-sided Wilcoxon + Holm–Bonferroni), Durham $`C_{10}/C_{100}`$, $`\mathrm{DR}_{q20} \le 20.0`$ and persistence invariants | `< 1 s` (aggregation) | `track_summary.json`, `manifest.json` |

Derived empirical matrices (without raw POS transaction rows) are shipped separately in `data/derived/dominicks_matrices.npz` (`M in {50, 75, 100}` Dominick's Beer Ridge cross-elasticity matrices, regular prices, base demands, raw margins, and `int64` UPCs 100% matched to `upcber.csv`).
