# NeuSolver v0.9.0 (NOVA Route)

**Neuro-Symbolic EVRPTW-NL Optimization Studio** — interactive web workbench powered by Node.js/Express with first-principles longitudinal vehicle physics, cold-weather battery derating, risk-aware Pareto guidance, live Leaflet.js + OpenStreetMap routing, streaming SSE/WebSocket solvers, exact binary MILP, and an independent physics auditor.

---

## Architecture

- **`physics.js`** — First-principles longitudinal vehicle dynamics & risk engine:
  - ISA atmosphere (`airDensityKgM3`), aerodynamic drag (`cd`, `frontal_area_m2`), headwind projection, speed-dependent rolling resistance, drivetrain efficiency curve, curvature cornering speed caps, SOC-limited regenerative braking, HVAC auxiliary load, and cold-weather battery derating (`usableBatteryFraction`).
  - `TimeDependentTravelTimeModel` with damped midpoint fixed-point solver and FIFO verification.
  - Great-circle Haversine distance (`haversineKm`) and local tangent-plane projection (`projectLatLonToKm`).
  - Monte-Carlo logit-noise ensemble uncertainty (`neuralEnsembleUncertainty` — zero probability inversion on blocked/zero arcs).
  - Single-source multi-objective **Pareto Label-Setting Router** (time, energy, risk) with discrete `CVaR_alpha`.
  - **Ornstein-Uhlenbeck storm scenario generator** with greedy O(N·K) **Wasserstein-1** scenario reduction.
  - Strict JSON serialization (`finiteMatrixToJson`) converting `Infinity`, `-Infinity`, and `NaN` to `null`.
- **`evrp.js`** — Hybrid EVRPTW-NL engine (`ALNS` + Contextual Bandit `UCB1`/`Thompson`/`Roulette` + 10-feature Physics-GNN edge scorer + Route-Pool Set-Partitioning Branch-and-Bound + independent `auditSolution` + exact binary Branch-and-Bound MILP solver). Enforces blocked corridors, station outages, CC-CV charging taper, and cold-weather battery derating identically in solver and auditor.
- **`server.js`** — Express + WebSocket API server on port `3000` with TTL/bounded async job storage, SSE/WS backpressure guards, and strict `422` validation.
- **`docs/index.html`** — Interactive studio UI featuring:
  - Dual-mode **Leaflet.js + OpenStreetMap** map layer (with automatic offline HiDPI Canvas fallback) and real-world presets (`bavaria_alps_geo`, `carpathians_corridor_geo`).
  - Live weather & risk controls (Ambient Temp, Headwind, Risk Aversion, Longitudinal Dynamics, Pareto guidance).
  - All 6 map editing tools (`Inspect`, `+ Customer`, `+ Charger`, `Outage`, `+ Storm`, `Block Road`).
  - **MILP Studio**, **Benchmarks** (historical Python/C++20 CSV artifacts — clearly separated from live Node.js timings), and **API Explorer**.
- **`tests/studio.test.js`** — Automated `node:test` verification suite covering physics invariants, risk/Pareto math, independent auditor tamper detection, and live HTTP endpoints.

---

## Quick Start

```bash
npm install
npm test        # Run automated unit & API integration tests
npm run lint    # Syntax validation across physics.js, evrp.js, server.js, tests/studio.test.js
npm start       # Launch studio at http://localhost:3000
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Engine version (`0.9.0`), backend capabilities, active jobs |
| `GET` | `/v1/presets` | Real-geo (`bavaria_alps_geo`, `carpathians_corridor_geo`) & synthetic presets |
| `GET` | `/v1/benchmarks` | Historical audit CSVs (`benchmarks/*.csv`) and `data/bandit_priors.json` |
| `GET` | `/v1/demo` | Synthetic EVRPTW-NL demo (`n_customers`, `iterations`, `seed`, `terrain`) |
| `POST` | `/v1/terrain_physics` | Square `(N×N)` longitudinal physics edge matrices, `usable_battery_frac`, optional `fifo_ok` (JSON-safe: `Infinity` → `null`) |
| `POST` | `/v1/neuro_guidance` | MC ensemble uncertainty, `risk_matrix`, `cvar_90`, OU/W1 storm weights, and per-customer Pareto paths |
| `POST` | `/v1/solve_evrp` | Full EVRPTW-NL solve with independent audit report |
| `POST` | `/v1/solve_evrp/stream` | Server-Sent Events (`progress` / `result` / `error`) |
| `WS` | `/v1/ws/solve_evrp` | Bidirectional WebSocket streaming with live cancel |
| `POST` | `/v1/solve_evrp/async` | Background solve job returning `job_id` (TTL evicted) |
| `GET` | `/v1/jobs/:jobId` | Poll async job status & telemetry |
| `POST` | `/v1/jobs/:jobId/cancel` | Cancel running async job |
| `POST` | `/v1/audit` | Independent first-principles audit of any solution |
| `POST` | `/v1/solve_milp` | Exact binary Branch-and-Bound MILP solver (up to 20 variables) |

---

## Scope & Historical Artifacts

- This repository snapshot runs as a self-contained **Node.js** web studio (`physics.js`, `evrp.js`, `server.js`, `docs/index.html`).
- Files in `benchmarks/*.csv` and `data/bandit_priors.json` are historical measurements from the Python/C++20 research releases and are labeled separately from live Node.js runtimes.
- Heuristic EVRPTW solutions do not claim global optimality unless explicitly stated (`optimality_proven: false`).

---

## Pushing to GitHub (`B13-ss/neusolver`)

From a local terminal after syncing/exporting this workspace:

```bash
git status
git add .
git commit -m "feat: upgrade NeuSolver to v0.9.0 (NOVA Route) with longitudinal physics, Pareto risk guidance, Leaflet OSM maps, and test suite"
git remote add origin https://github.com/B13-ss/neusolver.git  # skip if already set
git push -u origin main
```

In AI Studio, you can also click the inline **GitHub** button to sync directly to your repository.
