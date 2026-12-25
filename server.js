import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import express from 'express';
import cors from 'cors';
import { WebSocketServer } from 'ws';
import {
  WORLD_CITIES,
  auditSolution,
  buildCustomCorridorProblem,
  computeProblemGuidance,
  detectAirspaceConflicts,
  getPresetScenarios,
  loadBanditPriors,
  makeSyntheticSchneiderInstance,
  problemFromDict,
  resolveAirspaceConflicts,
  resolvePhysicsParams,
  resolveRouting,
  solveEvrp,
  solveMilp,
} from './evrp.js';
import {
  TimeDependentTravelTimeModel,
  computePhysicsEdgeMatrices,
  finiteMatrixToJson,
} from './physics.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT ?? 3000);
const HOST = '0.0.0.0';
const VERSION = '2.0.0';
const JOB_TTL_MS = 15 * 60 * 1000;
const MAX_JOBS = 100;
const MAX_ACTIVE_JOBS = 4;
const MAX_CONCURRENT_SOLVES = 8;
const MAX_CUSTOMERS = 150;
const MAX_VEHICLES = 40;
const MAX_STATIONS = 80;
let activeSolves = 0;

function validateProblemLimits(problem) {
  if (problem.customers.length > MAX_CUSTOMERS) {
    throw new Error(`Instance has ${problem.customers.length} customers; limit is ${MAX_CUSTOMERS}.`);
  }
  if (problem.vehicles.length > MAX_VEHICLES) {
    throw new Error(`Instance has ${problem.vehicles.length} vehicles; limit is ${MAX_VEHICLES}.`);
  }
  if (problem.stations.length > MAX_STATIONS) {
    throw new Error(`Instance has ${problem.stations.length} stations/hubs; limit is ${MAX_STATIONS}.`);
  }
}

const BANDIT_PRIORS_PATH = path.join(__dirname, 'data', 'bandit_priors.json');
const JOBS = new Map();

function pruneJobs() {
  const now = Date.now();
  for (const [id, job] of JOBS.entries()) {
    if (job.status !== 'RUNNING' && job.status !== 'CANCELLING' && now - job.created_at > JOB_TTL_MS) {
      JOBS.delete(id);
    }
  }
  while (JOBS.size > MAX_JOBS) {
    const oldest = JOBS.keys().next().value;
    JOBS.delete(oldest);
  }
}

function parseCsv(filePath) {
  if (!fs.existsSync(filePath)) return [];
  const lines = fs.readFileSync(filePath, 'utf-8').trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(',').map((h) => h.trim());
  return lines.slice(1).filter(Boolean).map((line) => {
    const cols = line.split(',').map((c) => c.trim());
    const obj = {};
    headers.forEach((h, i) => {
      const v = cols[i];
      if (v === 'True') obj[h] = true;
      else if (v === 'False') obj[h] = false;
      else if (v !== '' && Number.isFinite(Number(v))) obj[h] = Number(v);
      else obj[h] = v;
    });
    return obj;
  });
}

const app = express();
app.use(express.json({ limit: '10mb' }));

const corsEnv = (process.env.NEUSOLVER_CORS_ORIGINS ?? '').trim();
if (corsEnv) {
  const origins = corsEnv.split(',').map((s) => s.trim()).filter(Boolean);
  app.use(cors({ origin: origins, methods: ['GET', 'POST', 'OPTIONS'], allowedHeaders: ['*'] }));
}

app.get('/health', (_req, res) => {
  pruneJobs();
  const priors = loadBanditPriors(BANDIT_PRIORS_PATH);
  res.json({
    status: 'ok',
    platform: 'NeuSolver',
    version: VERSION,
    verticals: ['evrp'],
    milp_backend: 'nodejs-bnb',
    accel_backend: 'nodejs-js-bound-cache',
    torch_available: false,
    gnn_weights_available: false,
    gnn_v2_weights_available: false,
    gnn_v3_weights_available: false,
    gnn_trained: false,
    gnn_backend: 'physics-gnn-10feat',
    bandit_priors_available: fs.existsSync(BANDIT_PRIORS_PATH),
    bandit_priors_count: Object.keys(priors).length,
    active_jobs: [...JOBS.values()].filter((j) => j.status === 'RUNNING').length,
    active_solves: activeSolves,
    limits: {
      max_active_jobs: MAX_ACTIVE_JOBS,
      max_concurrent_solves: MAX_CONCURRENT_SOLVES,
      max_customers: MAX_CUSTOMERS,
      max_vehicles: MAX_VEHICLES,
      max_stations: MAX_STATIONS,
    },
    features: [
      'sse_stream',
      'websocket_stream',
      'async_jobs_ttl',
      'physics_gnn_10feat',
      'terrain_hazards',
      'terrain_physics',
      'neuro_guidance',
      'longitudinal_dynamics',
      'pareto_label_setting',
      'ou_storm_reduction',
      'leaflet_osm_map',
      'blocked_corridors',
      'station_outages',
      'route_pool_set_partitioning',
      'independent_auditor',
      'exact_binary_bnb_milp',
      'multimodal_fleet',
      'airspace_deconfliction_4d',
      'eurasia_corridor',
      'co2_emissions_audit',
      'modular_engine',
      'intermodal_transshipment',
      'tandem_drone_sync',
      'osrm_routing_adapter',
      'no_fly_zones',
      'world_scenario_builder',
      'independent_fleet_manager',
      'live_vehicle_simulation',
      'honest_feasibility_status',
    ],
  });
});

app.get('/v1/presets', (_req, res) => {
  try {
    res.json({ presets: Object.values(getPresetScenarios()) });
  } catch (err) {
    res.status(500).json({ detail: err.message });
  }
});

app.get('/v1/world_catalog', (_req, res) => {
  res.json({ cities: WORLD_CITIES, count: WORLD_CITIES.length });
});

app.post('/v1/scenarios/generate', (req, res) => {
  try {
    const problem = buildCustomCorridorProblem(req.body ?? {});
    validateProblemLimits(problem);
    res.json({ problem });
  } catch (err) {
    res.status(422).json({ detail: err.message });
  }
});

app.get('/v1/benchmarks', (_req, res) => {
  try {
    const dir = path.join(__dirname, 'benchmarks');
    const priorsRaw = loadBanditPriors(BANDIT_PRIORS_PATH);
    const banditPriors = Object.entries(priorsRaw)
      .map(([pair, vals]) => ({ pair, ...vals }))
      .sort((a, b) => b.weight - a.weight);

    res.json({
      source: 'benchmarks/*.csv + data/bandit_priors.json',
      note: 'Historical project-reported measurements from Python/C++20 audits (not live Node.js timings).',
      cpp_vs_python: parseCsv(path.join(dir, 'cpp_vs_python.csv')),
      ablation_results: parseCsv(path.join(dir, 'ablation_results.csv')),
      statistical_results: parseCsv(path.join(dir, 'statistical_results.csv')),
      competitor_comparison: parseCsv(path.join(dir, 'competitor_comparison.csv')),
      bandit_priors: banditPriors,
    });
  } catch (err) {
    res.status(500).json({ detail: err.message });
  }
});

app.post('/v1/audit', (req, res) => {
  try {
    const body = req.body ?? {};
    const problem = problemFromDict(body.problem);
    const physicsParams = resolvePhysicsParams(problem, body);
    const report = auditSolution(problem, body.result ?? {}, {
      useTerrain: body.use_terrain !== false,
      physicsParams,
    });
    res.json(report);
  } catch (err) {
    res.status(422).json({ detail: err.message });
  }
});

app.post('/v1/terrain_physics', (req, res) => {
  try {
    const body = req.body ?? {};
    const distKm = body.dist_km;
    if (!Array.isArray(distKm) || distKm.length < 1 || distKm.length > 250) {
      res.status(422).json({ detail: 'dist_km must be a non-empty square matrix with size in [1, 250]' });
      return;
    }
    const mats = computePhysicsEdgeMatrices({
      distKm,
      baseSpeedKmph: body.base_speed_kmph ?? 70.0,
      elevM: body.elev_m ?? null,
      curvatureKmInv: body.curvature_km_inv ?? null,
      ambientTempC: body.ambient_temp_c ?? 20.0,
      windHeadwindKmh: body.wind_headwind_kmh ?? 0.0,
      stormZones: body.storm_zones ?? [],
      blockedEdges: body.blocked_edges ?? [],
      offlineStations: body.offline_stations ?? [],
      params: body.params ?? null,
      payloadDeliveredFrac: body.payload_delivered_frac ?? 0.0,
      soc: body.soc ?? 0.8,
    });

    let fifoOk = null;
    if (body.speed_profile !== undefined && body.speed_profile !== null) {
      const tdModel = new TimeDependentTravelTimeModel(body.speed_profile);
      fifoOk = tdModel.verifyFifo(Number(body.fifo_dist_km ?? 25.0), Number(body.fifo_grid_min ?? 360));
    }

    res.json({
      time_min: finiteMatrixToJson(mats.time_min, 4),
      energy_kwh: finiteMatrixToJson(mats.energy_kwh, 4),
      effective_speed_kmph: finiteMatrixToJson(mats.effective_speed_kmph, 3),
      slope_pct: finiteMatrixToJson(mats.slope_pct, 5),
      storm_severity: finiteMatrixToJson(mats.storm_severity, 4),
      blocked_mask: mats.blocked_mask,
      traction_force_n: finiteMatrixToJson(mats.traction_force_n, 2),
      regen_fraction: finiteMatrixToJson(mats.regen_fraction, 4),
      hvac_kwh: finiteMatrixToJson(mats.hvac_kwh, 4),
      usable_battery_frac: Math.round(mats.usable_battery_frac * 10000) / 10000,
      fifo_ok: fifoOk,
    });
  } catch (err) {
    res.status(422).json({ detail: err.message });
  }
});

app.post('/v1/neuro_guidance', (req, res) => {
  try {
    const body = req.body ?? {};
    const problem = problemFromDict(body.problem);
    const totalNodes = 1 + problem.customers.length + problem.stations.length;
    if (totalNodes > 100) {
      res.status(422).json({ detail: `Instance has ${totalNodes} nodes; /v1/neuro_guidance supports up to 100 nodes.` });
      return;
    }
    const result = computeProblemGuidance(problem, body);
    res.json(result);
  } catch (err) {
    res.status(422).json({ detail: err.message });
  }
});

app.post('/v1/airspace/check', (req, res) => {
  try {
    const body = req.body ?? {};
    const problem = problemFromDict(body.problem);
    const routes = body.routes ?? body.result?.routes ?? {};
    if (body.resolve === true) {
      const { routes: resolvedRoutes, report } = resolveAirspaceConflicts(problem, routes);
      res.json({ ...report, routes: resolvedRoutes });
      return;
    }
    const conflicts = detectAirspaceConflicts(problem, routes);
    res.json({
      airspace_safe: conflicts.length === 0,
      remaining_conflicts: conflicts.length,
      conflicts,
    });
  } catch (err) {
    res.status(422).json({ detail: err.message });
  }
});

app.post('/v1/routing/resolve', async (req, res) => {
  try {
    const body = req.body ?? {};
    const problem = problemFromDict(body.problem);
    const result = await resolveRouting(problem, {
      routing_provider: body.routing_provider ?? 'osrm',
      timeoutMs: body.timeout_ms ?? 2500,
      includeElevation: body.include_elevation === true,
      includePolylines: body.include_polylines !== false,
      polylinePairs: body.polyline_pairs ?? [],
    });
    res.json(result);
  } catch (err) {
    res.status(422).json({ detail: err.message });
  }
});

app.post('/v1/solve_milp', (req, res) => {
  try {
    const result = solveMilp(req.body ?? {});
    res.json(result);
  } catch (err) {
    res.status(422).json({ detail: err.message });
  }
});

app.post('/v1/solve_evrp', async (req, res) => {
  if (activeSolves >= MAX_CONCURRENT_SOLVES) {
    res.status(429).json({ detail: `Solver saturated (${activeSolves}/${MAX_CONCURRENT_SOLVES} active solves). Retry shortly.` });
    return;
  }
  let entered = false;
  try {
    const body = req.body ?? {};
    const problem = problemFromDict(body.problem);
    validateProblemLimits(problem);
    activeSolves++;
    entered = true;
    const { formatted } = await solveEvrp(problem, body);
    res.json(formatted);
  } catch (err) {
    res.status(422).json({ detail: err.message });
  } finally {
    if (entered) activeSolves = Math.max(0, activeSolves - 1);
  }
});

app.post('/v1/solve_evrp/stream', async (req, res) => {
  if (activeSolves >= MAX_CONCURRENT_SOLVES) {
    res.status(429).json({ detail: `Solver saturated (${activeSolves}/${MAX_CONCURRENT_SOLVES} active solves). Retry shortly.` });
    return;
  }
  let problem;
  const body = req.body ?? {};
  try {
    problem = problemFromDict(body.problem);
    validateProblemLimits(problem);
  } catch (err) {
    res.status(422).json({ detail: err.message });
    return;
  }

  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  let cancelled = false;
  res.on('close', () => {
    if (!res.writableEnded) cancelled = true;
  });

  activeSolves++;
  try {
    const { formatted } = await solveEvrp(problem, body, {
      isCancelled: () => cancelled,
      onProgress: (ev) => {
        if (!cancelled && !res.writableNeedDrain && !res.writableEnded) {
          res.write(`event: progress\ndata: ${JSON.stringify(ev)}\n\n`);
        }
      },
    });
    if (!cancelled) {
      res.write(`event: result\ndata: ${JSON.stringify(formatted)}\n\n`);
    }
  } catch (err) {
    if (!cancelled) {
      res.write(`event: error\ndata: ${JSON.stringify({ message: err.message })}\n\n`);
    }
  } finally {
    activeSolves = Math.max(0, activeSolves - 1);
    res.end();
  }
});

app.post('/v1/solve_evrp/async', (req, res) => {
  pruneJobs();
  const runningJobs = [...JOBS.values()].filter((j) => j.status === 'RUNNING' || j.status === 'CANCELLING').length;
  if (runningJobs >= MAX_ACTIVE_JOBS) {
    res.status(429).json({ detail: `Too many active async jobs (${runningJobs}/${MAX_ACTIVE_JOBS}). Wait or cancel an existing job.` });
    return;
  }
  let problem;
  const body = req.body ?? {};
  try {
    problem = problemFromDict(body.problem);
    validateProblemLimits(problem);
  } catch (err) {
    res.status(422).json({ detail: err.message });
    return;
  }

  const jobId = crypto.randomUUID();
  const job = {
    job_id: jobId,
    status: 'RUNNING',
    created_at: Date.now(),
    cancelled: false,
    latest_telemetry: null,
    result: null,
    error: null,
  };
  JOBS.set(jobId, job);

  setImmediate(async () => {
    activeSolves++;
    try {
      const { formatted } = await solveEvrp(problem, body, {
        isCancelled: () => job.cancelled,
        onProgress: (ev) => {
          job.latest_telemetry = ev;
        },
      });
      job.result = formatted;
      job.status = job.cancelled ? 'CANCELLED' : 'COMPLETED';
    } catch (err) {
      job.error = err.message;
      job.status = 'FAILED';
    } finally {
      activeSolves = Math.max(0, activeSolves - 1);
    }
  });

  res.json({ job_id: jobId, status: 'RUNNING' });
});

app.get('/v1/jobs/:jobId', (req, res) => {
  pruneJobs();
  const job = JOBS.get(req.params.jobId);
  if (!job) {
    res.status(404).json({ detail: `unknown job_id: ${req.params.jobId}` });
    return;
  }
  res.json({
    job_id: job.job_id,
    status: job.status,
    latest_telemetry: job.latest_telemetry,
    result: job.result,
    error: job.error,
  });
});

app.post('/v1/jobs/:jobId/cancel', (req, res) => {
  const job = JOBS.get(req.params.jobId);
  if (!job) {
    res.status(404).json({ detail: `unknown job_id: ${req.params.jobId}` });
    return;
  }
  job.cancelled = true;
  if (job.status === 'RUNNING') job.status = 'CANCELLING';
  res.json({ job_id: job.job_id, status: job.status });
});

app.get('/v1/demo', async (req, res) => {
  const rawCust = Number(req.query.n_customers ?? 20);
  const rawIter = Number(req.query.iterations ?? 60);
  const rawSeed = Number(req.query.seed ?? 2026);
  const nCustomers = Math.max(4, Math.min(100, Number.isFinite(rawCust) ? rawCust : 20));
  const iterations = Math.max(0, Math.min(1000, Number.isFinite(rawIter) ? rawIter : 60));
  const seed = Number.isFinite(rawSeed) ? rawSeed : 2026;
  const useBanditPriors = String(req.query.use_bandit_priors ?? 'true') !== 'false';
  const terrain = String(req.query.terrain ?? 'false') === 'true';

  try {
    const problem = makeSyntheticSchneiderInstance({
      nCustomers,
      nStations: Math.max(4, Math.floor(nCustomers / 5)),
      seed,
      terrain,
      nonlinearCharging: terrain,
    });
    const { formatted } = await solveEvrp(problem, {
      iterations,
      seed,
      use_bandit_priors: useBanditPriors,
      use_terrain: terrain,
    });
    res.json(formatted);
  } catch (err) {
    res.status(500).json({ detail: err.message });
  }
});

// Serve static assets, examples, benchmarks, data, and two web apps (/ showcase, /studio workbench)
app.get('/firebase-applet-config.json', (_req, res) => {
  res.set('Cache-Control', 'no-store');
  res.sendFile(path.join(__dirname, 'firebase-applet-config.json'));
});
app.use('/assets', express.static(path.join(__dirname, 'assets')));
app.use('/examples', express.static(path.join(__dirname, 'examples')));
app.use('/benchmarks', express.static(path.join(__dirname, 'benchmarks')));
app.use('/data', express.static(path.join(__dirname, 'data')));
app.use(express.static(path.join(__dirname, 'docs'), { index: false, redirect: false }));

app.get('/', (_req, res) => {
  res.sendFile(path.join(__dirname, 'docs', 'landing.html'));
});

app.get('/studio', (_req, res) => {
  res.sendFile(path.join(__dirname, 'docs', 'index.html'));
});

app.get('*', (_req, res) => {
  res.sendFile(path.join(__dirname, 'docs', 'landing.html'));
});

const server = http.createServer(app);

// Bidirectional WebSocket streaming multiplexed on port 3000 with live cancel
const wss = new WebSocketServer({ server, path: '/v1/ws/solve_evrp' });
wss.on('connection', (ws) => {
  let cancelled = false;
  let started = false;
  ws.on('close', () => { cancelled = true; });
  ws.on('message', async (raw) => {
    try {
      const msg = JSON.parse(raw.toString('utf-8'));
      if (msg.action === 'cancel') {
        cancelled = true;
        return;
      }
      if (started) return;
      if (activeSolves >= MAX_CONCURRENT_SOLVES) {
        if (ws.readyState === 1) {
          ws.send(JSON.stringify({ type: 'error', data: { message: 'Solver saturated; retry shortly.' } }));
        }
        return;
      }
      started = true;
      const problem = problemFromDict(msg.problem);
      validateProblemLimits(problem);
      activeSolves++;
      try {
        const { formatted } = await solveEvrp(problem, msg, {
          isCancelled: () => cancelled,
          onProgress: (ev) => {
            if (!cancelled && ws.readyState === 1 && ws.bufferedAmount < 1_000_000) {
              ws.send(JSON.stringify({ type: 'progress', data: ev }));
            }
          },
        });
        if (!cancelled && ws.readyState === 1) {
          ws.send(JSON.stringify({ type: 'result', data: formatted }));
        }
      } finally {
        activeSolves = Math.max(0, activeSolves - 1);
      }
    } catch (err) {
      if (ws.readyState === 1) {
        ws.send(JSON.stringify({ type: 'error', data: { message: err.message } }));
      }
    } finally {
      if (!started || ws.readyState === 1) {
        setTimeout(() => { try { ws.close(); } catch { /* noop */ } }, 40);
      }
    }
  });
});

const isMainModule = process.argv[1] && path.resolve(process.argv[1]) === __filename;
if (isMainModule) {
  server.listen(PORT, HOST, () => {
    console.log(`NeuSolver v${VERSION} server running at http://${HOST}:${PORT}`);
  });
}

export { app, server, wss };
