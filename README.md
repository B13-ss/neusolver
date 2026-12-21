# NeuSolver

**Neural-Symbolic Optimization Technologies**  
*Solve Smarter. Move Further.*

NeuSolver is a unified optimization platform organized around a reusable mathematical core and domain-specific vertical engines.

## Repository architecture

```text
neusolver/
├── src/neusolver/
│   ├── core/
│   │   ├── model.py          # Small modeling facade; SciPy/HiGHS MILP backend
│   │   └── neural.py         # Explicit extension point for learned guidance
│   ├── verticals/evrp/       # NOVA Route EVRPTW heuristic engine
│   └── api/server.py         # Unified REST API
├── examples/                 # EVRPTW demo instance
├── tests/
└── assets/                   # Brand assets
```

## What is implemented

- A unified Python package named `neusolver`.
- A general linear/MILP modeling facade with continuous, integer and binary variables.
- MILP optimization through SciPy's `milp` interface (HiGHS backend).
- NOVA Route's constraint-first EVRPTW engine, including multi-vehicle assignment, time windows, battery constraints, charging stops, ALNS, regret repair and local search.
- Unified FastAPI endpoints: `/v1/solve_milp` and `/v1/solve_evrp`.
- Tests for a binary MILP and the EVRPTW demo.

## Important scope and honest limitations

This is an integrated research prototype, not a Gurobi competitor yet. The MILP core delegates to SciPy/HiGHS; it does not contain a proprietary branch-and-bound implementation. The EVRP vertical is a heuristic and does not prove optimality. The neural module is an extension point only: no trained GNN, learned branching policy, CUDA kernel, or warm-start integration is claimed in this release.

The earlier proposed EVRP-to-MILP formulation is intentionally not wired in: its battery/charging and route-structure constraints need a rigorous formulation and validation before they can safely be used for feasibility claims. The EVRP vertical therefore continues to use the existing validated evaluator and heuristic path.

## Install

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -e '.[api,dev]'
```

## Run tests

```bash
pytest -q
```

## Run the API

```bash
uvicorn neusolver.api.server:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## API examples

### MILP

`POST /v1/solve_milp`

```json
{
  "objective": [3, 2],
  "sense": "max",
  "constraints": [{"coeffs": [2, 1], "sense": "<=", "rhs": 2}],
  "lb": [0, 0], "ub": [1, 1], "vtypes": ["B", "B"]
}
```

### EVRPTW

`POST /v1/solve_evrp`

```json
{
  "problem": {"depot": {}, "customers": [], "vehicles": []},
  "iterations": 600,
  "seed": 17
}
```

Use `examples/evrptw_demo.json` for a complete EVRP payload.

## Brand

The official identity is **NeuSolver**, minimal black/white with a restrained electric-blue accent. The first vertical product remains **NOVA Route**.
