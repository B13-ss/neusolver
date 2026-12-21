# NeuSolver v0.5.0 — Scientific Validation, Benchmark & Architecture Report

## 1. Version & Package Integrity
All package references are unified to `0.5.0` via `src/neusolver/__init__.py` (`__version__ = "0.5.0"`), covering `pyproject.toml`, `neusolver.api.server` (FastAPI metadata and `/health`), and `neusolver.verticals.evrp.cli` (`--version`). Enforced by `tests/test_v05_validation.py::test_version_consistency_everywhere`.

## 2. Environment & Honest Limitations
- Verified runtime: Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2 (HiGHS), FastAPI 0.139.2, OR-Tools 9.14.6206, `g++` (C++20 `ctypes` kernel active).
- Unavailable in this sandbox environment (not fabricated): `pyvrp`, `highspy`, `hypothesis`, `psutil`, `pytest`, `numba`, `torch`.
- Academic benchmarks use deterministic Schneider-format (`StringID Type x y demand ReadyTime DueDate ServiceTime` + `Q/C/r/g/v` trailer) instances because original Schneider et al. (2014) external `.txt` files are not bundled in the repository.

## 3. Architecture & Mathematical Guarantees
```
GNN Edge Scoring (P_ij)
  -> Neural Candidate Guidance (Granular Top-K)
  -> Polymerase-Log Swarm (64-bit Codons + Log-Semiring + Proofreading)
  -> Independent Physical Auditor (src/neusolver/verticals/evrp/auditor.py)
  -> ALNS Refinement (O(1) REF delta screening + C++20 2-opt + RRT/SA + UCB1/Thompson)
  -> Elite Route Pool
  -> Restricted Set-Partitioning MILP (HiGHS)
  -> Final First-Principles Audit
```
- `metadata["solution_type"]` explicitly distinguishes `"heuristic_incumbent"` from `"proven_global_optimum"`.
- `metadata["restricted_pool_status"]` uses `"OPTIMAL_OVER_POOL"` (never mislabeled as globally optimal).
- `CodonEncoder`: exact lossless bit-packing for integer fields (`node_id`, `node_type`, `affinity_tier`, and quantized keys `tw_slack_q`, `energy_or_soc_q`); continuous `tw_slack` and `energy_or_soc` have bounded 16-bit fixed-point quantization error `<= scale / 65535`.
- `LogSemiringMatrix`: sanitizes NaN/Inf inputs and computes numerically stable `logsumexp`, `soft_min`, `soft_max`, and Boltzmann distributions.

## 4. Verified Results (CSV artifacts in `benchmarks/`)
- **Full test suite**: **29 / 29 passing** (unit, regression, Schneider parser, stress 500c, MILP presolve/cuts/B&C, neural/bandit/SSE/async/cancel API, differential O(1) delta testing, independent first-principles auditor, fuzz bit-packing, NaN/Inf semiring stability, cover-cut exhaustive validity).
- **C++20 vs Pure Python (`benchmarks/cpp_vs_python.csv`)**: `10.9x` (`100x100`), `16.2x` (`250x250`), `16.5x` (`500x500`) with max error `<= 5.68e-14`.
- **Ablation (`benchmarks/ablation_results.csv`, `c101_21`, 5 seeds)**:
  - `ALNS_only`: mean `494.22`, best `488.34`, std `5.33`
  - `Polymerase_only`: mean `829.25`, best `829.25`, std `0.00` (pool seeder, not standalone optimizer)
  - `GNN+ALNS`: mean `488.49`, best `487.70`, std `0.63`
  - `Full_Hybrid`: mean **`488.00`**, best **`486.61`**, std `0.78`
- **20-Seed Reliability (`benchmarks/statistical_results.csv`)**: `100.0%` feasibility and `100.0%` independent audit pass across all 80 runs (`evrptw_demo`, `c101_21`, `r101_21`, `rc101_21`).
- **OR-Tools 9.14.6206 Head-to-Head (`benchmarks/competitor_comparison.csv`, identical CVRPTW, 2s limit)**:
  - `cvrptw_25c`: NeuSolver `339.96` (4v, `1.097s`) vs OR-Tools `339.01` (4v, `2.029s`) -> `+0.28%`
  - `cvrptw_50c`: NeuSolver **`588.93`** (7v, `1.863s`) vs OR-Tools `589.64` (7v, `2.002s`) -> **`-0.12%`**
