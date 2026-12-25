# NeuSolver Python / C++20 Engine (`engine-py/`)

This directory holds the clean, un-hashed Python and C++20 source tree restored from the original NeuSolver uploads (previously scattered inside `public/assets/aistudio/`).

## Layout
- `src/neusolver/core/` — MILP solver (`model.py`), GNN edge scorer (`neural.py`), Polymerase sampler (`polymerase.py`)
- `src/neusolver/verticals/evrp/` — EVRPTW solver, independent auditor, terrain/longitudinal physics, Pareto/risk guidance, C++20 kernel (`_fast_kernel.cpp`, `_accel.py`)
- `src/neusolver/api/` — FastAPI server (`server.py`) and terrain physics router (`terrain_api.py`)
- `src/neusolver/learning/nale/` — Adaptive learning data collector
- `data/bandit_priors.json` — Historical ALNS bandit priors
- `tests/` — 14 Python test modules

## Missing Artifacts Not Included in Uploads
Binary and build files from the original local repo were not uploaded here and should be copied in locally if running the Python/C++20 engine:
- `pyproject.toml`
- `gnn_edge_scorer_v2.pt` / `gnn_edge_scorer_v3_600.pt` (trained PyTorch weights — ignored by `.gitignore`)
- Compiled `_fast_kernel.so` shared library

## Live Web Studio (Repo Root)
The root directory hosts **NOVA Route v1.1.0** (Node.js/Express + `src/engine/` + Firebase + Apple-style `/` showcase + `/studio` workbench), kept at root so hosted previews and `npm start` work out of the box.
