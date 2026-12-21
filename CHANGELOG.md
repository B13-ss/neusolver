# Changelog

## 0.5.0
- Unified version metadata (`0.5.0`) across `pyproject.toml`, `neusolver.__version__`, FastAPI server, and CLI (`--version`).
- Added independent first-principles EVRPTW-NL auditor (`src/neusolver/verticals/evrp/auditor.py`).
- Hardened `LogSemiringMatrix` against NaN/Inf inputs and added `unique_feasible_per_second`, `feasible_pct`, and `elite_diversity_jaccard` to `SwarmStats`.
- Separated restricted Set-Partitioning pool optimality (`OPTIMAL_OVER_POOL`) from global optimality (`proven_global_optimum` vs `heuristic_incumbent`) in `SolveResult.metadata`.
- Added `tests/test_v05_validation.py` (version consistency, fuzz bit-packing, NaN/Inf semiring stability, O(1) differential delta tests, independent auditor, exhaustive MILP cover-cut validity, concurrent API jobs & cancellation).
- Added reproducible CSV benchmarks under `benchmarks/` (`cpp_vs_python.csv`, `ablation_results.csv`, `statistical_results.csv`, `competitor_comparison.csv`) including live comparison against Google OR-Tools 9.14.6206.

## 0.4.0
- Added Polymerase-Log Transduction Engine (`src/neusolver/core/polymerase.py`) and integrated it into `EVRPTWSolver`.

## 0.3.0
- Added C++20 hot-path acceleration kernel, O(1) REF delta evaluation, CC-CV charging physics, GNN edge scorer, Contextual Bandit, Exact Set-Partitioning MILP, Presolve/Branch-and-Cut, SSE/WebSocket streaming API, and Schneider et al. (2014) parser.
