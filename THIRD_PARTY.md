# External data sources and software licenses

## Licensing scheme and legal rationale

- **Source code (`retail_pricing_or/`, `experiments/`, `tests/`):** distributed under the **MIT License** (`LICENSE`). Every core and optional Python dependency uses a permissive license (`MIT`, `BSD-3-Clause`, `Apache-2.0`, or `PSF-2.0`), with zero copyleft code imported or bundled.
- **Derived numerical matrices and run archives (`data/derived/`, `data/runs/`):** distributed under **Creative Commons Attribution-NonCommercial 4.0 International** (`data/LICENSE`, `CC BY-NC 4.0`). The NonCommercial scope is adopted deliberately to honor the upstream academic/non-commercial terms governing Dominick's Finer Foods (Chicago Booth Kilts Center; HuggingFace `qbz506/dreamprice-dominicks-cso` under `CC BY-NC 4.0`) and dunnhumby *Breakfast at the Frat* (dunnhumby Limited academic/non-commercial terms), from which `data/derived/dominicks_matrices.npz` and several aggregate benchmark ledgers in `data/runs/` are derived.
- **Raw third-party datasets:** **none** of the raw POS scanner dumps or external benchmark archives are redistributed in this repository. All raw data paths under `data/raw/` are gitignored; `experiments/fetch_data.py` documents upstream URLs, DOIs, and SHA-256 checksums for direct retrieval from each primary provider under that provider's own terms. No third-party patent rights are granted or implied.

## External datasets (primary-source audit)

| Dataset | Upstream source / identifier | In this repository | Verified upstream license / terms |
|---|---|---|---|
| **Dominick's Finer Foods** (Beer `wber`/`upcber`; Canned Soup `wcso`/`upccso`; Orange Juice `wojc`; Canned Tuna `wtna`) | James M. Kilts Center for Marketing, University of Chicago Booth School of Business (`https://www.chicagobooth.edu/research/kilts/datasets/dominicks`); Canned Soup mirror `huggingface.co/datasets/qbz506/dreamprice-dominicks-cso`; Orange Juice & Canned Tuna published academic subsets from CRAN `bayesm` v3.1-7 (`orangeJuice.rda`, `tuna.rda`) | Raw scanner CSVs are **not** included. Shipped: derived Ridge/margin numerical matrices for Beer (`M = 50, 75, 100`) in `data/derived/dominicks_matrices.npz` and aggregate run outputs in `data/runs/` under `CC BY-NC 4.0` (`data/LICENSE`). No `bayesm` R code or `.rda` files are bundled or imported. | Kilts Center: **academic research / non-commercial use only**, no raw file redistribution, mandatory attribution to the James M. Kilts Center for Marketing at the University of Chicago Booth School of Business. HuggingFace CSO mirror: **CC BY-NC 4.0**. CRAN `bayesm`: **GPL (>= 2)** (used offline only; not linked or redistributed). |
| **dunnhumby — Breakfast at the Frat** (156-week POS panel, 4 categories, 2009–2011) | dunnhumby Limited Source Files (`https://www.dunnhumby.com/source-files/`) | Raw `Breakfast_at_the_Frat.xlsx` is **not** included. Only aggregate POS structure and persistence metrics appear in `data/runs/` under `CC BY-NC 4.0` (`data/LICENSE`). | dunnhumby Limited Terms & Conditions: **personal, educational, academic research, and non-commercial use only**; IP owned by dunnhumby Limited; unauthorized redistribution of the raw workbook prohibited. |
| **UCI Online Retail** (ID `#352`, 541,909 UK e-commerce transactions, 2010–2011) | Daqing Chen (London South Bank University), UCI Machine Learning Repository, [doi:10.24432/C5BW33](https://doi.org/10.24432/C5BW33) | Raw `online_retail.xlsx` is **not** included. Only aggregate panel and basket-graph summary metrics appear in `data/runs/`. | **CC BY 4.0** (Creative Commons Attribution 4.0 International), verified on UCI ML Repository record `#352`. |
| **Cross-Elastic Pricing Benchmark Archive** (`CT_10`, `SA_50`, `MA_500`, `qap_dataset.zip`) | R. Pérez-Castillo & F. Lorente (2025/2026), Zenodo record `17204960`, [doi:10.5281/zenodo.17204960](https://doi.org/10.5281/zenodo.17204960) | Raw `qap_dataset.zip` is **not** included; fetched directly from Zenodo into gitignored `data/raw/` by `experiments/fetch_data.py`. Only aggregate benchmark run outputs appear in `data/runs/`. | **CC BY 4.0** (`cc-by-4.0`, open access), verified directly via the Zenodo REST API (`https://zenodo.org/api/records/17204960`). |
| **Durham Promotion Cannibalization Archive** (`10_*.txt`, `100_*.txt`, `durham_mirkarimi_2024.zip`) | P. Mirkarimi & N. Chancellor (2024), Durham University Research Data Repository, [doi:10.15128/r2j6731386t](https://doi.org/10.15128/r2j6731386t) | Raw `durham_mirkarimi_2024.zip` is **not** included; fetched directly from Durham into gitignored `data/raw/` by `experiments/fetch_data.py`. Only aggregate benchmark run outputs appear in `data/runs/`. | **CC BY 4.0** (Creative Commons Attribution 4.0 International), verified directly in `Mirkarimi_ExperimentalLinearPenalties_README.txt` inside the archive and on the Durham Research Data Repository record. |

## Software libraries (nine-package paper manifest + optional utilities)

All nine packages recorded in Online Supplement Table S1.1 were audited against their installed distribution metadata and upstream repositories:

| Package | Paper version | Role | Verified license |
|---|---|---|---|
| `Python` | `3.11.9` | Core runtime (`arm64` / CPU) | `PSF-2.0` (Python Software Foundation License 2.0) |
| `NumPy` | `2.4.6` | Dense linear algebra, Ising conversions, RNG seeding | `BSD-3-Clause` (binary wheel SPDX: `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`) |
| `SciPy` | `1.17.1` | Sparse matrices, max-flow, two-sided Wilcoxon tests | `BSD-3-Clause` |
| `HiGHS` (`highspy`) | `1.16.0` | Single-threaded LP/MILP (`Stair-0/1`, `RLT-1`, `FO_HiGHS`, exact proofs) | `MIT` |
| `Clarabel` | `0.11.1` | Interior-point conic solver for DW `SDP`, `SDP+TRI`, and `QCR` | `Apache-2.0` |
| `cvxpy` | `1.9.4` | Conic modeling interface for `Clarabel` relaxations | `Apache-2.0` |
| `dimod` | `0.12.23` | Binary quadratic model (BQM) and Ising representations | `Apache-2.0` |
| `dwave-neal` (`neal`) | `0.6.0` | Simulated annealing kernel (`AL_SA`, `Noisy20_SA`) | `Apache-2.0` |
| `minorminer` | `0.2.23` | Heuristic minor embedding onto Pegasus `P16` and Zephyr `Z15` | `Apache-2.0` (verified in distribution `licenses/LICENSE` and `dwavesystems/minorminer`) |

Optional packages used only by figure rendering, raw POS ingestion, or the test suite (`pip install -e ".[experiments,test]"`):

| Package | Role | Verified license |
|---|---|---|
| `matplotlib` | Vector PDF figure reproduction (`experiments/figures/`) | `PSF-based` (Matplotlib License) |
| `pandas` | Optional raw POS CSV/Excel parsing (`retail_pricing_or/instances.py`) | `BSD-3-Clause` |
| `openpyxl` | Optional `.xlsx` reader for raw `Breakfast_at_the_Frat.xlsx` and `online_retail.xlsx` | `MIT` |
| `pytest` | Automated verification test suite (`tests/`) | `MIT` |

All Domain-Wall, guarded Lagrangian `QPBO-P`, sparse `Temporal RLT-1`, polyhedral/SDP/QCR, and `CT`/`CT2D` windowed matheuristic solvers in `retail_pricing_or/` were implemented from scratch directly from the mathematical formulations in the accompanying manuscript and cited literature.
