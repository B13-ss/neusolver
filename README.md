# NeuSolver v1.1.0 (NOVA Route)

**Modular Multi-Modal Neuro-Symbolic Logistics Studio** — interactive web workbench powered by Node.js/Express with a clean `src/engine/` architecture, heterogeneous four-mode fleet physics (`ev_truck`, `ice_truck`, `cargo_plane`, `drone`), cooperative intermodal transshipment (`cargo_plane → truck → tandem drone`), optional real-world **OSRM** road routing with deterministic Haversine fallback, 3D directional airspace deconfliction with no-fly zones, live Leaflet.js + OpenStreetMap maps, streaming SSE/WebSocket solvers, exact binary MILP, and an independent zero-cache auditor.

---

## Architecture (`src/engine/`)

```text
evrp.js                        # Backward-compatible barrel re-export
physics.js                     # First-principles longitudinal dynamics, ISA density, Pareto/CVaR, OU/W1 storms
server.js                      # Express + WebSocket API server (port 3000)
src/engine/
  ├── models.js                # Domain models, validation, coord helpers, RNG, bandit priors, intermodal links
  ├── physics.js               # Multi-modal arc physics (EV, ICE, Aviation, Drone) & refill/turnaround timing
  ├── airspace.js              # 3D directional flight levels (FL300–FL390, 120–400m), NFZs, 4D deconfliction
  ├── routing_provider.js      # OSRM Table/Route + Open-Elevation adapter (LRU cache, timeout, Haversine fallback)
  ├── auditor.js               # Independent zero-cache auditor (physics, airspace, NFZ, transfer & tandem sync)
  ├── solver.js                # Contextual Bandit ALNS, intermodal/tandem sync, pool set-partitioning, binary MILP
  └── presets.js               # Built-in presets incl. eurasia_corridor & intermodal_tandem_eu
docs/index.html                # Dual-mode Leaflet OSM + offline Canvas Workbench UI
tests/studio.test.js           # Automated node:test regression & integration suite
```

### Key v1.1.0 Capabilities
- **Cooperative Intermodal Transshipment (`transfer_hub`)**: Long-haul `cargo_plane` legs hand off cargo to `ev_truck`/`ice_truck` with enforced `outbound_departure >= inbound_arrival + transfer_minutes`.
- **Tandem Drone-Truck Synchronization**: Drones launch from and recover back onto a carrier truck rendezvous stop with audited sync buffers (`drone_launch`, `drone_recover`).
- **Real-World Road Network (`routing_provider: "osrm" | "haversine"`)**: Queries public OSRM Table/Route APIs (+ optional Open-Elevation) with strict timeouts, bounded LRU caching, GeoJSON Leaflet polylines, and automatic deterministic fallback to `Haversine × road_factor` when offline or rate-limited.
- **No-Fly Zones & 4D Airspace Deconfliction**: Directional flight-level stratification (eastbound odd / westbound even), pairwise separation resolution, and independent no-fly zone breach detection.

---

## Quick Start

```bash
npm install
npm test        # Run all unit, intermodal, OSRM, airspace, and HTTP API tests
npm run lint    # Syntax check across physics.js, evrp.js, server.js, src/engine/*.js, tests/studio.test.js
npm start       # Launch studio at http://localhost:3000
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Engine version (`1.1.0`), backend capabilities, active jobs |
| `GET` | `/v1/presets` | `eurasia_corridor`, `intermodal_tandem_eu`, real-geo & synthetic presets |
| `GET` | `/v1/benchmarks` | Historical Python/C++20 audit CSVs (`benchmarks/*.csv`) and `data/bandit_priors.json` |
| `GET` | `/v1/demo` | Synthetic EVRPTW-NL demo (`n_customers`, `iterations`, `seed`, `terrain`) |
| `POST` | `/v1/routing/resolve` | OSRM driving matrix + polylines with automatic Haversine fallback |
| `POST` | `/v1/airspace/check` | 4D spatiotemporal airspace conflict detection & resolution |
| `POST` | `/v1/terrain_physics` | Square `(N×N)` longitudinal physics edge matrices, `usable_battery_frac`, optional `fifo_ok` |
| `POST` | `/v1/neuro_guidance` | MC ensemble uncertainty, `risk_matrix`, `cvar_90`, OU/W1 storm weights, Pareto paths |
| `POST` | `/v1/solve_evrp` | Full multi-modal solve + intermodal/tandem sync + 4D deconfliction + audit |
| `POST` | `/v1/solve_evrp/stream` | Server-Sent Events (`progress` / `result` / `error`) |
| `WS` | `/v1/ws/solve_evrp` | Bidirectional WebSocket streaming with live cancel |
| `POST` | `/v1/solve_evrp/async` | Background solve job returning `job_id` (TTL evicted) |
| `GET` | `/v1/jobs/:jobId` | Poll async job status & telemetry |
| `POST` | `/v1/jobs/:jobId/cancel` | Cancel running async job |
| `POST` | `/v1/audit` | Independent first-principles audit of any solution |
| `POST` | `/v1/solve_milp` | Exact binary Branch-and-Bound MILP solver (up to 20 variables) |

---

## Pushing to GitHub (`B13-ss/neusolver`)

From a local terminal after syncing/exporting this workspace:

```bash
git status
git add .
git commit -m "feat: upgrade NeuSolver to v1.1.0 (modular src/engine, intermodal tandem drones, OSRM routing, NFZ auditing)"
git remote add origin https://github.com/B13-ss/neusolver.git  # skip if already set
git push -u origin main
```

In AI Studio, you can also click the inline **GitHub** button to sync directly to your repository.
