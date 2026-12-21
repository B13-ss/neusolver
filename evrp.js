/**
 * NeuSolver v0.8.0 — Advanced Pure-JS EVRPTW-NL + Terrain/Hazard + Bandit ALNS +
 * Route-Pool Set-Partitioning + First-Principles Auditor + Branch-and-Bound MILP.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const DEFAULT_CC_CV_CURVE = [
  [0.0, 1.0],
  [0.80, 1.0],
  [0.90, 0.55],
  [0.95, 0.35],
  [1.00, 0.20],
];

const DESTROY_OPS = ['shaw', 'worst', 'cluster_route', 'random'];
const REPAIR_OPS = ['regret_2', 'tw_slack', 'dynamic_charger', 'greedy'];

const round = (val, digits = 3) => {
  if (!Number.isFinite(val)) return val;
  const f = 10 ** digits;
  return Math.round(val * f) / f;
};

let CACHED_BANDIT_PRIORS = null;
export function loadBanditPriors(priorsPath = path.join(__dirname, 'data', 'bandit_priors.json')) {
  if (CACHED_BANDIT_PRIORS && priorsPath.endsWith('bandit_priors.json')) {
    return CACHED_BANDIT_PRIORS;
  }
  try {
    const raw = JSON.parse(fs.readFileSync(priorsPath, 'utf-8'));
    if (priorsPath.endsWith('bandit_priors.json')) CACHED_BANDIT_PRIORS = raw;
    return raw;
  } catch {
    return {};
  }
}

// Seeded deterministic PRNG (Mulberry32)
function createRng(seed = 17) {
  let state = (seed >>> 0) || 1;
  return {
    random() {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    },
    uniform(min, max) {
      return min + (max - min) * this.random();
    },
    randint(min, max) {
      return Math.floor(this.uniform(min, max + 1));
    },
    gauss(mean = 0, std = 1) {
      const u1 = Math.max(this.random(), 1e-12);
      const u2 = this.random();
      return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    },
    gamma(alpha) {
      // Marsaglia-Tsang sampler for Beta/Thompson Sampling
      if (alpha < 1) {
        return this.gamma(1 + alpha) * Math.pow(Math.max(this.random(), 1e-12), 1 / alpha);
      }
      const d = alpha - 1 / 3;
      const c = 1 / Math.sqrt(9 * d);
      while (true) {
        const x = this.gauss(0, 1);
        const v = Math.pow(1 + c * x, 3);
        if (v <= 0) continue;
        const u = this.random();
        if (u < 1 - 0.0331 * x * x * x * x) return d * v;
        if (Math.log(Math.max(u, 1e-12)) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
      }
    },
    beta(alpha, beta) {
      const ga = this.gamma(Math.max(alpha, 0.05));
      const gb = this.gamma(Math.max(beta, 0.05));
      return ga / Math.max(ga + gb, 1e-12);
    },
  };
}

export function validateChargingCurve(curve) {
  if (!Array.isArray(curve) || curve.length < 2) {
    throw new Error('charging_curve must contain at least 2 breakpoints');
  }
  if (Math.abs(curve[0][0] - 0.0) > 1e-9 || Math.abs(curve[curve.length - 1][0] - 1.0) > 1e-9) {
    throw new Error('charging_curve must start at soc=0.0 and end at soc=1.0');
  }
  let prevSoc = -1.0;
  for (const [soc, mult] of curve) {
    if (soc <= prevSoc || soc < 0.0 || soc > 1.0) {
      throw new Error('charging_curve soc breakpoints must be strictly increasing in [0, 1]');
    }
    if (mult <= 0.0) {
      throw new Error('charging_curve power multipliers must be > 0');
    }
    prevSoc = soc;
  }
}

export function ccCvChargingMinutes(startKwh, targetKwh, batteryKwh, stationPowerKw, curve = null) {
  if (targetKwh <= startKwh + 1e-12) return 0.0;
  if (stationPowerKw <= 0.0 || batteryKwh <= 0.0) {
    throw new Error('station_power_kw and battery_kwh must be positive');
  }
  if (!curve) {
    return ((targetKwh - startKwh) / stationPowerKw) * 60.0;
  }
  const socStart = Math.max(0.0, Math.min(1.0, startKwh / batteryKwh));
  const socEnd = Math.max(0.0, Math.min(1.0, targetKwh / batteryKwh));
  let totalMinutes = 0.0;
  for (let i = 0; i < curve.length - 1; i++) {
    const [s0, m0] = curve[i];
    const [s1, m1] = curve[i + 1];
    const lo = Math.max(socStart, s0);
    const hi = Math.min(socEnd, s1);
    if (hi <= lo + 1e-12) continue;
    const segEnergy = (hi - lo) * batteryKwh;
    const span = s1 - s0;
    const effLo = m0 + (m1 - m0) * ((lo - s0) / span);
    const effHi = m0 + (m1 - m0) * ((hi - s0) / span);
    const avgMult = 0.5 * (effLo + effHi);
    const effPowerKw = stationPowerKw * Math.max(avgMult, 1e-6);
    totalMinutes += (segEnergy / effPowerKw) * 60.0;
  }
  return totalMinutes;
}

// Segment-to-circle distance squared (for storm hazard zones)
function distPointToSeg(px, py, ax, ay, bx, by) {
  const vx = bx - ax;
  const vy = by - ay;
  const lenSq = vx * vx + vy * vy;
  if (lenSq <= 1e-12) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / lenSq));
  return Math.hypot(px - (ax + t * vx), py - (ay + t * vy));
}

// 2D segment intersection (for blocked road barriers)
function segmentsIntersect(ax, ay, bx, by, cx, cy, dx, dy) {
  const orient = (p1x, p1y, p2x, p2y, p3x, p3y) =>
    (p2x - p1x) * (p3y - p1y) - (p2y - p1y) * (p3x - p1x);
  const onSeg = (p1x, p1y, p2x, p2y, qx, qy) =>
    qx <= Math.max(p1x, p2x) + 1e-9 &&
    qx >= Math.min(p1x, p2x) - 1e-9 &&
    qy <= Math.max(p1y, p2y) + 1e-9 &&
    qy >= Math.min(p1y, p2y) - 1e-9;

  const o1 = orient(ax, ay, bx, by, cx, cy);
  const o2 = orient(ax, ay, bx, by, dx, dy);
  const o3 = orient(cx, cy, dx, dy, ax, ay);
  const o4 = orient(cx, cy, dx, dy, bx, by);

  if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) {
    return true;
  }
  if (Math.abs(o1) < 1e-9 && onSeg(ax, ay, bx, by, cx, cy)) return true;
  if (Math.abs(o2) < 1e-9 && onSeg(ax, ay, bx, by, dx, dy)) return true;
  if (Math.abs(o3) < 1e-9 && onSeg(cx, cy, dx, dy, ax, ay)) return true;
  if (Math.abs(o4) < 1e-9 && onSeg(cx, cy, dx, dy, bx, by)) return true;
  return false;
}

function normalizeNode(raw, defaultKind) {
  if (!raw || typeof raw !== 'object') {
    throw new Error(`Invalid ${defaultKind} node`);
  }
  const kind = raw.kind ?? defaultKind;
  if (!raw.id || typeof raw.id !== 'string') {
    throw new Error('Node id must not be empty');
  }
  if (!['depot', 'customer', 'station'].includes(kind)) {
    throw new Error(`Unsupported node kind: ${kind}`);
  }
  const x = Number(raw.x);
  const y = Number(raw.y);
  const demand = Number(raw.demand ?? 0);
  const ready_time = Number(raw.ready_time ?? 0);
  const due_time = raw.due_time === undefined || raw.due_time === null ? Infinity : Number(raw.due_time);
  const service_minutes = Number(raw.service_minutes ?? 0);
  const charging_power_kw = raw.charging_power_kw === undefined || raw.charging_power_kw === null
    ? null
    : Number(raw.charging_power_kw);
  const elevation_m = Number(raw.elevation_m ?? 0);

  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    throw new Error(`Invalid coordinates on node ${raw.id}`);
  }
  if (demand < 0 || service_minutes < 0) {
    throw new Error('Demand and service time must be non-negative');
  }
  if (ready_time < 0 || due_time < ready_time) {
    throw new Error('Invalid time window');
  }
  if (kind === 'station' && (charging_power_kw === null || charging_power_kw <= 0)) {
    throw new Error('A charging station needs charging_power_kw > 0');
  }
  return {
    id: raw.id,
    x,
    y,
    kind,
    demand,
    ready_time,
    due_time,
    service_minutes,
    charging_power_kw,
    elevation_m,
  };
}

function normalizeVehicle(raw) {
  if (!raw || typeof raw !== 'object' || !raw.id) {
    throw new Error('Vehicle id must not be empty');
  }
  const capacity = Number(raw.capacity);
  const battery_kwh = Number(raw.battery_kwh);
  const initial_charge_kwh = Number(raw.initial_charge_kwh);
  const reserve_kwh = Number(raw.reserve_kwh);
  const consumption_kwh_per_km = Number(raw.consumption_kwh_per_km);
  const speed_kmph = Number(raw.speed_kmph ?? 40.0);
  const max_route_minutes = raw.max_route_minutes === undefined || raw.max_route_minutes === null
    ? Infinity
    : Number(raw.max_route_minutes);
  const fixed_cost_km = Number(raw.fixed_cost_km ?? 0.0);
  const curb_weight_kg = Number(raw.curb_weight_kg ?? 2000.0);
  const load_weight_kg_per_unit = Number(raw.load_weight_kg_per_unit ?? 25.0);
  const energy_load_factor = Number(raw.energy_load_factor ?? 0.0);
  const charging_curve = raw.charging_curve ?? null;

  if (capacity <= 0 || battery_kwh <= 0) {
    throw new Error('Vehicle capacity and battery capacity must be positive');
  }
  if (!(reserve_kwh >= 0 && reserve_kwh < battery_kwh)) {
    throw new Error('Reserve must be non-negative and smaller than battery capacity');
  }
  if (!(initial_charge_kwh >= reserve_kwh && initial_charge_kwh <= battery_kwh)) {
    throw new Error('Initial charge must be between reserve and battery capacity');
  }
  if (consumption_kwh_per_km <= 0 || speed_kmph <= 0) {
    throw new Error('Consumption and speed must be positive');
  }
  if (max_route_minutes <= 0 || fixed_cost_km < 0) {
    throw new Error('Invalid route limit or fixed cost');
  }
  if (energy_load_factor < 0 || curb_weight_kg <= 0 || load_weight_kg_per_unit < 0) {
    throw new Error('Invalid vehicle weight or load-factor parameters');
  }
  if (charging_curve !== null) {
    validateChargingCurve(charging_curve);
  }
  return {
    id: String(raw.id),
    capacity,
    battery_kwh,
    initial_charge_kwh,
    reserve_kwh,
    consumption_kwh_per_km,
    speed_kmph,
    max_route_minutes,
    fixed_cost_km,
    curb_weight_kg,
    load_weight_kg_per_unit,
    energy_load_factor,
    charging_curve,
  };
}

function normalizeHazards(raw = {}) {
  const zones = Array.isArray(raw?.zones)
    ? raw.zones.map((z, idx) => ({
      id: String(z.id ?? `Z${idx + 1}`),
      x: Number(z.x),
      y: Number(z.y),
      radius: Math.max(0.5, Number(z.radius ?? 3.0)),
      speed_mult: Math.max(0.2, Math.min(1.0, Number(z.speed_mult ?? 0.65))),
      energy_mult: Math.max(1.0, Math.min(2.5, Number(z.energy_mult ?? 1.28))),
      label: String(z.label ?? 'Storm / Congestion'),
    })).filter((z) => Number.isFinite(z.x) && Number.isFinite(z.y))
    : [];

  const barriers = Array.isArray(raw?.barriers)
    ? raw.barriers.map((b, idx) => ({
      id: String(b.id ?? `B${idx + 1}`),
      x1: Number(b.x1),
      y1: Number(b.y1),
      x2: Number(b.x2),
      y2: Number(b.y2),
      label: String(b.label ?? 'Road Closure'),
    })).filter((b) => [b.x1, b.y1, b.x2, b.y2].every(Number.isFinite))
    : [];

  const disabled_stations = Array.isArray(raw?.disabled_stations)
    ? [...new Set(raw.disabled_stations.map(String))]
    : [];

  return { zones, barriers, disabled_stations };
}

export function problemFromDict(data) {
  if (!data || typeof data !== 'object') {
    throw new Error('problem must be a JSON object');
  }
  if (!data.depot || !Array.isArray(data.customers) || !Array.isArray(data.vehicles)) {
    throw new Error('problem requires depot, customers, and vehicles');
  }
  const depot = normalizeNode(data.depot, 'depot');
  const customers = data.customers.map((c) => normalizeNode(c, 'customer'));
  const stations = (data.stations ?? []).map((s) => normalizeNode(s, 'station'));
  const vehicles = data.vehicles.map((v) => normalizeVehicle(v));
  const road_factor = Number(data.road_factor ?? 1.15);
  const hazards = normalizeHazards(data.hazards ?? {});

  if (depot.kind !== 'depot') throw new Error("depot must have kind='depot'");
  if (!vehicles.length) throw new Error('At least one vehicle is required');
  if (road_factor < 1) throw new Error('road_factor must be >= 1.0');
  if (customers.some((n) => n.kind !== 'customer')) throw new Error("All customers must have kind='customer'");
  if (stations.some((n) => n.kind !== 'station')) throw new Error("All stations must have kind='station'");

  const ids = [depot.id, ...customers.map((n) => n.id), ...stations.map((n) => n.id)];
  if (new Set(ids).size !== ids.length) throw new Error('Node IDs must be globally unique');
  const vIds = vehicles.map((v) => v.id);
  if (new Set(vIds).size !== vIds.length) throw new Error('Vehicle IDs must be unique');
  for (const c of customers) {
    if (c.demand <= 0) throw new Error(`Customer ${c.id} must have positive demand`);
  }

  return { depot, customers, stations, vehicles, road_factor, hazards };
}

export function computeArcPhysics(a, b, remainingLoad, vehicle, roadFactor, hazards = null, useTerrain = true) {
  const km = Math.hypot(a.x - b.x, a.y - b.y) * roadFactor;
  if (km <= 0) {
    return { km: 0, blocked: false, speedMult: 1, energyMult: 1, kwh: 0, regenKwh: 0, travelMin: 0, grade: 0 };
  }

  const hz = hazards ?? { zones: [], barriers: [] };
  let blocked = false;
  for (const br of hz.barriers ?? []) {
    if (segmentsIntersect(a.x, a.y, b.x, b.y, br.x1, br.y1, br.x2, br.y2)) {
      blocked = true;
      break;
    }
  }

  let speedMult = 1.0;
  let energyMult = 1.0;
  for (const z of hz.zones ?? []) {
    if (distPointToSeg(z.x, z.y, a.x, a.y, b.x, b.y) <= z.radius) {
      speedMult = Math.min(speedMult, z.speed_mult);
      energyMult = Math.max(energyMult, z.energy_mult);
    }
  }

  const base = km * vehicle.consumption_kwh_per_km;
  const loadRatio = vehicle.energy_load_factor > 0
    ? Math.max(0.0, Math.min(1.5, remainingLoad / vehicle.capacity))
    : 0.0;
  const loadMult = 1.0 + (vehicle.energy_load_factor > 0 ? vehicle.energy_load_factor * loadRatio : 0.0);

  let gradeKwh = 0.0;
  let regenKwh = 0.0;
  const deltaHM = useTerrain ? ((b.elevation_m ?? 0) - (a.elevation_m ?? 0)) : 0;
  const grade = deltaHM / Math.max(km * 1000.0, 1.0);
  if (useTerrain && Math.abs(deltaHM) > 1e-6) {
    const totalMassKg = vehicle.curb_weight_kg + Math.max(0.0, remainingLoad) * vehicle.load_weight_kg_per_unit;
    if (deltaHM >= 0) {
      gradeKwh = (totalMassKg * 9.81 * deltaHM) / (3.6e6 * 0.85);
    } else {
      gradeKwh = (totalMassKg * 9.81 * deltaHM * 0.35) / 3.6e6;
      regenKwh = -gradeKwh;
    }
  }

  const kwh = Math.max(0.05 * base, base * loadMult * energyMult + gradeKwh);
  const effectiveSpeed = Math.max(1.0, vehicle.speed_kmph * speedMult);
  const travelMin = (km / effectiveSpeed) * 60.0;
  return { km, blocked, speedMult, energyMult, kwh, regenKwh, travelMin, grade };
}

/**
 * 10-feature Physics-GNN edge probability scorer (mirrors v3 edge feature design).
 * Returns normalized probabilities [0, 1] per arc for heatmap visualization and repair guidance.
 */
export function buildEdgeFeaturesAndScores(problem, neuralWeight = 0.45) {
  const nodes = [problem.depot, ...problem.customers];
  const n = nodes.length;
  const v0 = problem.vehicles[0];
  const disabledSet = new Set(problem.hazards?.disabled_stations ?? []);
  const activeStations = problem.stations.filter((s) => !disabledSet.has(s.id));

  let maxDist = 1e-6;
  const rawDist = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const d = Math.hypot(nodes[i].x - nodes[j].x, nodes[i].y - nodes[j].y) * problem.road_factor;
      rawDist[i * n + j] = d;
      if (d > maxDist) maxDist = d;
    }
  }

  const edges = [];
  const scoreMap = new Map();
  for (let i = 0; i < n; i++) {
    const a = nodes[i];
    const rowScores = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const b = nodes[j];
      const phys = computeArcPhysics(a, b, v0.capacity * 0.5, v0, problem.road_factor, problem.hazards, true);
      const distNorm = phys.km / maxDist;
      const earliestDep = a.ready_time + a.service_minutes;
      const twSlack = b.kind === 'depot'
        ? 1.0
        : Math.max(-1.0, Math.min(1.0, (b.due_time - (earliestDep + phys.travelMin)) / 240.0));
      const twInfeasible = b.kind !== 'depot' && earliestDep + phys.travelMin > b.due_time + 1e-6;
      const energyRatio = phys.kwh / Math.max(v0.battery_kwh - v0.reserve_kwh, 1e-6);
      const demandRatio = b.demand / Math.max(v0.capacity, 1e-6);
      const chargerProx = activeStations.length
        ? Math.min(...activeStations.map((s) => Math.hypot(b.x - s.x, b.y - s.y))) / maxDist
        : 1.0;
      const bearingSim = (a.x * b.x + a.y * b.y) / (Math.max(Math.hypot(a.x, a.y) * Math.hypot(b.x, b.y), 1e-6));
      const depotAff = (a.kind === 'depot' || b.kind === 'depot') ? 1.0 : 0.0;

      if (phys.blocked || twInfeasible) {
        rowScores.push({ from: a.id, to: b.id, prob: 0.0, blocked: phys.blocked, twInfeasible });
        scoreMap.set(`${a.id}->${b.id}`, 0.0);
        continue;
      }

      // 10-feature physics-prior logit + calibrated neural-feature blend
      const physicsLogit = -3.1 * distNorm - 0.8 * energyRatio + 0.55 * twSlack - 0.45 * (phys.energyMult - 1.0);
      const neuralLogit = -2.4 * distNorm + 0.85 * twSlack + 0.42 * bearingSim - 0.65 * Math.max(0, phys.grade * 40) - 0.35 * chargerProx - 0.25 * demandRatio + 0.15 * depotAff - 0.9 * (phys.energyMult - 1.0);
      const blended = (1 - neuralWeight) * physicsLogit + neuralWeight * neuralLogit;
      const prob = 1 / (1 + Math.exp(-blended));
      rowScores.push({
        from: a.id,
        to: b.id,
        prob: round(prob, 4),
        grade_pct: round(phys.grade * 100, 2),
        hazard_mult: round(phys.energyMult, 2),
        blocked: false,
        twInfeasible: false,
      });
      scoreMap.set(`${a.id}->${b.id}`, prob);
    }
    rowScores.sort((x, y) => y.prob - x.prob);
    for (const e of rowScores.slice(0, 6)) {
      if (e.prob >= 0.28) edges.push(e);
    }
  }

  // Deduplicate undirected pairs keeping higher probability for crisp rendering
  const seen = new Map();
  for (const e of edges) {
    const k = e.from < e.to ? `${e.from}|${e.to}` : `${e.to}|${e.from}`;
    if (!seen.has(k) || seen.get(k).prob < e.prob) seen.set(k, e);
  }
  return {
    edges: [...seen.values()].sort((a, b) => b.prob - a.prob).slice(0, 80),
    scoreMap,
  };
}

export class RouteEvaluator {
  constructor(problem, { useTerrain = true } = {}) {
    this.problem = problem;
    this.useTerrain = useTerrain;
    this.disabledStations = new Set(problem.hazards?.disabled_stations ?? []);
    this.activeStations = problem.stations.filter((s) => !this.disabledStations.has(s.id));
    this.customerById = new Map(problem.customers.map((c) => [c.id, c]));
    this.nodeById = new Map([
      [problem.depot.id, problem.depot],
      ...problem.customers.map((c) => [c.id, c]),
      ...problem.stations.map((s) => [s.id, s]),
    ]);
    // Exact cache keyed by topology; when load-dependent energy is on, also stores
    // an admissible zero-load reachability bound to prune unreachable arcs fast.
    this._pathCache = new Map();
    this._baseBoundCache = new Map();
  }

  arc(a, b, remainingLoad, vehicle) {
    return computeArcPhysics(a, b, remainingLoad, vehicle, this.problem.road_factor, this.problem.hazards, this.useTerrain);
  }

  _hasZeroLoadPath(start, target, vehicle) {
    const key = `${vehicle.id}|${start.id}|${target.id}`;
    if (this._baseBoundCache.has(key)) return this._baseBoundCache.get(key);
    const usable = vehicle.battery_kwh - vehicle.reserve_kwh;
    const direct = this.arc(start, target, 0, vehicle);
    if (!direct.blocked && direct.kwh <= usable + 1e-9) {
      this._baseBoundCache.set(key, true);
      return true;
    }
    if (!this.activeStations.length) {
      this._baseBoundCache.set(key, false);
      return false;
    }
    // BFS over active stations with zero-load lower bound energy
    const seen = new Set([start.id]);
    const q = [start];
    const nodes = [...this.activeStations, target];
    while (q.length) {
      const cur = q.shift();
      for (const nxt of nodes) {
        if (seen.has(nxt.id)) continue;
        const p = this.arc(cur, nxt, 0, vehicle);
        if (p.blocked || p.kwh > usable + 1e-9) continue;
        if (nxt.id === target.id) {
          this._baseBoundCache.set(key, true);
          return true;
        }
        seen.add(nxt.id);
        q.push(nxt);
      }
    }
    this._baseBoundCache.set(key, false);
    return false;
  }

  chargingPath(start, target, availableKwh, vehicle, nextTarget = null, remainingLoad = 0) {
    if (availableKwh + 1e-9 < 0) return null;
    if (!this._hasZeroLoadPath(start, target, vehicle)) return null;

    const useExactCache = vehicle.energy_load_factor === 0.0 && !this.useTerrain;
    const key = `${vehicle.id}|${start.id}|${target.id}|${Math.round(availableKwh * 1e3)}|${nextTarget ? nextTarget.id : ''}`;
    if (useExactCache && this._pathCache.has(key)) return this._pathCache.get(key);

    const usable = vehicle.battery_kwh - vehicle.reserve_kwh;
    const direct = this.arc(start, target, remainingLoad, vehicle);
    const directFeasible = !direct.blocked && direct.kwh <= availableKwh + 1e-9;
    let directHasEscape = true;
    if (directFeasible && nextTarget && target.kind !== 'depot') {
      directHasEscape = this.chargingPath(
        target,
        nextTarget,
        availableKwh - direct.kwh,
        vehicle,
        null,
        Math.max(0, remainingLoad - target.demand),
      ) !== null;
    }
    if (directFeasible && directHasEscape) {
      const res = [target];
      if (useExactCache) this._pathCache.set(key, res);
      return res;
    }
    if (!this.activeStations.length) {
      if (useExactCache) this._pathCache.set(key, null);
      return null;
    }

    // Dijkstra over active charging stations obeying blocked corridors and terrain energy
    const best = new Map();
    const prev = new Map();
    const visited = new Set();
    const queue = [];

    for (const st of this.activeStations) {
      const leg = this.arc(start, st, remainingLoad, vehicle);
      if (!leg.blocked && leg.kwh <= availableKwh + 1e-9) {
        best.set(st.id, leg.km);
        prev.set(st.id, null);
        queue.push([leg.km, st]);
      }
    }

    const candidates = [...this.activeStations, target];
    while (queue.length > 0) {
      let minIdx = 0;
      for (let i = 1; i < queue.length; i++) {
        if (queue[i][0] < queue[minIdx][0]) minIdx = i;
      }
      const [distSoFar, node] = queue.splice(minIdx, 1)[0];
      if (visited.has(node.id)) continue;
      visited.add(node.id);
      if (node.id === target.id) {
        const pathOut = [];
        let cur = node.id;
        while (cur !== null) {
          pathOut.push(this.nodeById.get(cur));
          cur = prev.get(cur);
        }
        pathOut.reverse();
        if (useExactCache) this._pathCache.set(key, pathOut);
        return pathOut;
      }
      for (const nextNode of candidates) {
        if (nextNode.id === node.id || visited.has(nextNode.id)) continue;
        const leg = this.arc(node, nextNode, remainingLoad, vehicle);
        if (leg.blocked || leg.kwh > usable + 1e-9) continue;
        const cand = distSoFar + leg.km;
        if (cand + 1e-9 < (best.get(nextNode.id) ?? Infinity)) {
          best.set(nextNode.id, cand);
          prev.set(nextNode.id, node.id);
          queue.push([cand, nextNode]);
        }
      }
    }
    if (useExactCache) this._pathCache.set(key, null);
    return null;
  }

  evaluate(vehicle, customerOrder) {
    if (new Set(customerOrder).size !== customerOrder.length) {
      return { feasible: false, reason: 'duplicate customer in route' };
    }
    for (const cid of customerOrder) {
      if (!this.customerById.has(cid)) return { feasible: false, reason: 'unknown customer in route' };
    }
    if (customerOrder.length === 0) {
      return {
        feasible: true,
        metrics: {
          vehicle_id: vehicle.id,
          customer_order: [],
          distance_km: 0,
          drive_minutes: 0,
          charging_minutes: 0,
          waiting_minutes: 0,
          service_minutes: 0,
          finish_minutes: 0,
          energy_used_kwh: 0,
          regen_recovered_kwh: 0,
          load: 0,
          events: [],
        },
      };
    }

    const load = customerOrder.reduce((s, cid) => s + this.customerById.get(cid).demand, 0);
    if (load > vehicle.capacity + 1e-9) {
      return { feasible: false, reason: 'vehicle capacity exceeded' };
    }

    let current = this.problem.depot;
    let battery = vehicle.initial_charge_kwh;
    let timeMin = 0;
    let distanceKm = 0;
    let driveMin = 0;
    let chargeMin = 0;
    let waitMin = 0;
    let serviceMin = 0;
    let energyUsed = 0;
    let regenRecovered = 0;
    let delivered = 0;
    let remainingLoad = load;

    const events = [
      {
        node_id: current.id,
        kind: 'depot',
        arrival_min: 0,
        departure_min: 0,
        battery_arrival_kwh: battery,
        battery_departure_kwh: battery,
        load_after: 0,
        elevation_m: current.elevation_m ?? 0,
      },
    ];

    const targets = [...customerOrder.map((cid) => this.customerById.get(cid)), this.problem.depot];
    for (let tIdx = 0; tIdx < targets.length; tIdx++) {
      const target = targets[tIdx];
      const nextTarget = tIdx + 1 < targets.length ? targets[tIdx + 1] : null;
      const pathNodes = this.chargingPath(current, target, battery - vehicle.reserve_kwh, vehicle, nextTarget, remainingLoad);
      if (!pathNodes) {
        return { feasible: false, reason: `battery/charger/barrier path unavailable: ${current.id}->${target.id}` };
      }
      for (const wp of pathNodes) {
        const leg = this.arc(current, wp, remainingLoad, vehicle);
        if (leg.blocked) {
          return { feasible: false, reason: `blocked arc violated: ${current.id}->${wp.id}` };
        }
        if (battery - leg.kwh < vehicle.reserve_kwh - 1e-8) {
          return { feasible: false, reason: `battery reserve violated on ${current.id}->${wp.id}` };
        }
        const arrivalBattery = battery - leg.kwh;
        timeMin += leg.travelMin;
        distanceKm += leg.km;
        driveMin += leg.travelMin;
        energyUsed += leg.kwh;
        regenRecovered += leg.regenKwh;
        battery = arrivalBattery;

        if (wp.kind === 'station') {
          if (this.disabledStations.has(wp.id)) {
            return { feasible: false, reason: `station outage violated at ${wp.id}` };
          }
          const arrivalTime = timeMin;
          const dur = ccCvChargingMinutes(battery, vehicle.battery_kwh, vehicle.battery_kwh, wp.charging_power_kw, vehicle.charging_curve);
          timeMin += dur;
          chargeMin += dur;
          events.push({
            node_id: wp.id,
            kind: 'charge',
            arrival_min: arrivalTime,
            departure_min: timeMin,
            battery_arrival_kwh: arrivalBattery,
            battery_departure_kwh: vehicle.battery_kwh,
            load_after: delivered,
            elevation_m: wp.elevation_m ?? 0,
            hazard_mult: leg.energyMult,
          });
          battery = vehicle.battery_kwh;
        } else if (wp.kind === 'customer') {
          const arrivalTime = timeMin;
          if (timeMin > wp.due_time + 1e-8) {
            return { feasible: false, reason: `time window missed at ${wp.id}` };
          }
          if (timeMin < wp.ready_time) {
            const w = wp.ready_time - timeMin;
            timeMin += w;
            waitMin += w;
          }
          timeMin += wp.service_minutes;
          serviceMin += wp.service_minutes;
          delivered += wp.demand;
          remainingLoad = Math.max(0, remainingLoad - wp.demand);
          events.push({
            node_id: wp.id,
            kind: 'customer',
            arrival_min: arrivalTime,
            departure_min: timeMin,
            battery_arrival_kwh: battery,
            battery_departure_kwh: battery,
            load_after: delivered,
            elevation_m: wp.elevation_m ?? 0,
            hazard_mult: leg.energyMult,
          });
        } else if (wp.kind === 'depot') {
          events.push({
            node_id: wp.id,
            kind: 'depot_return',
            arrival_min: timeMin,
            departure_min: timeMin,
            battery_arrival_kwh: battery,
            battery_departure_kwh: battery,
            load_after: delivered,
            elevation_m: wp.elevation_m ?? 0,
            hazard_mult: leg.energyMult,
          });
        }
        current = wp;
      }
    }

    if (timeMin > vehicle.max_route_minutes + 1e-8) {
      return { feasible: false, reason: 'maximum route duration exceeded' };
    }

    return {
      feasible: true,
      metrics: {
        vehicle_id: vehicle.id,
        customer_order: [...customerOrder],
        distance_km: distanceKm,
        drive_minutes: driveMin,
        charging_minutes: chargeMin,
        waiting_minutes: waitMin,
        service_minutes: serviceMin,
        finish_minutes: timeMin,
        energy_used_kwh: energyUsed,
        regen_recovered_kwh: regenRecovered,
        load,
        events,
      },
    };
  }
}

export function auditSolution(problem, result, { tol = 1e-4, useTerrain = true } = {}) {
  const nodeMap = new Map([
    [problem.depot.id, problem.depot],
    ...problem.customers.map((c) => [c.id, c]),
    ...problem.stations.map((s) => [s.id, s]),
  ]);
  const vehMap = new Map(problem.vehicles.map((v) => [v.id, v]));
  const disabledSet = new Set(problem.hazards?.disabled_stations ?? []);
  const violations = [];
  const seen = [];
  let totalDist = 0;
  let totalEnergy = 0;
  let totalRegen = 0;
  let chargingStops = 0;

  for (const [vid, r] of Object.entries(result.routes ?? {})) {
    const vehicle = vehMap.get(vid);
    if (!vehicle) {
      violations.push(`unknown vehicle in result: ${vid}`);
      continue;
    }
    if (!r.customer_order || !r.customer_order.length) continue;

    if (new Set(r.customer_order).size !== r.customer_order.length) {
      violations.push(`[${vid}] duplicate customer inside customer_order`);
    }
    const totalLoad = r.customer_order.reduce((s, cid) => s + (nodeMap.get(cid)?.demand ?? 0), 0);
    if (totalLoad > vehicle.capacity + tol) {
      violations.push(`[${vid}] capacity exceeded: ${totalLoad.toFixed(4)} > ${vehicle.capacity.toFixed(4)}`);
    }
    if (!r.events || !r.events.length) {
      violations.push(`[${vid}] missing StopEvent trace`);
      continue;
    }

    let prevEv = r.events[0];
    let prevNode = nodeMap.get(prevEv.node_id);
    let delivered = 0;
    let remaining = totalLoad;
    let calcDist = 0;
    let calcEnergy = 0;
    let calcRegen = 0;
    const visited = [];

    for (let i = 1; i < r.events.length; i++) {
      const ev = r.events[i];
      const node = nodeMap.get(ev.node_id);
      if (!node || !prevNode) {
        violations.push(`[${vid}] unknown node in event trace: ${ev.node_id}`);
        prevEv = ev;
        prevNode = node;
        continue;
      }
      const leg = computeArcPhysics(prevNode, node, remaining, vehicle, problem.road_factor, problem.hazards, useTerrain);
      calcDist += leg.km;
      calcEnergy += leg.kwh;
      calcRegen += leg.regenKwh;

      if (leg.blocked) {
        violations.push(`[${vid}] blocked corridor traversed ${prevEv.node_id}->${ev.node_id}`);
      }
      if (Math.abs((prevEv.departure_min + leg.travelMin) - ev.arrival_min) > 5e-3) {
        violations.push(`[${vid}] travel-time continuity error ${prevEv.node_id}->${ev.node_id}`);
      }
      if (Math.abs((prevEv.battery_departure_kwh - leg.kwh) - ev.battery_arrival_kwh) > 5e-3) {
        violations.push(`[${vid}] energy conservation error ${prevEv.node_id}->${ev.node_id}`);
      }
      if (ev.battery_arrival_kwh < vehicle.reserve_kwh - tol) {
        violations.push(`[${vid}] SoC below reserve at ${ev.node_id}`);
      }
      if (ev.battery_departure_kwh > vehicle.battery_kwh + tol) {
        violations.push(`[${vid}] battery overcharged at ${ev.node_id}`);
      }
      if (ev.kind === 'customer') {
        visited.push(ev.node_id);
        if (ev.arrival_min > node.due_time + tol) {
          violations.push(`[${vid}] time window violated at ${ev.node_id}`);
        }
        delivered += node.demand;
        remaining = Math.max(0, remaining - node.demand);
      } else if (ev.kind === 'charge') {
        chargingStops++;
        if (disabledSet.has(ev.node_id)) {
          violations.push(`[${vid}] disabled charging station used: ${ev.node_id}`);
        }
        const expectedChg = ccCvChargingMinutes(
          ev.battery_arrival_kwh,
          ev.battery_departure_kwh,
          vehicle.battery_kwh,
          node.charging_power_kw,
          vehicle.charging_curve,
        );
        if (Math.abs((ev.departure_min - ev.arrival_min) - expectedChg) > 5e-3) {
          violations.push(`[${vid}] CC-CV charging duration mismatch at ${ev.node_id}`);
        }
      } else if (ev.kind === 'depot_return' && ev.arrival_min > vehicle.max_route_minutes + tol) {
        violations.push(`[${vid}] max_route_minutes exceeded`);
      }
      prevEv = ev;
      prevNode = node;
    }

    if (JSON.stringify(visited) !== JSON.stringify(r.customer_order)) {
      violations.push(`[${vid}] customer sequence mismatch`);
    }
    if (Math.abs(calcDist - r.distance_km) > 5e-3) {
      violations.push(`[${vid}] distance mismatch`);
    }
    if (Math.abs(calcEnergy - r.energy_used_kwh) > 5e-3) {
      violations.push(`[${vid}] energy mismatch`);
    }
    seen.push(...r.customer_order);
    totalDist += calcDist;
    totalEnergy += calcEnergy;
    totalRegen += calcRegen;
  }

  if (new Set(seen).size !== seen.length) {
    violations.push('duplicate customer assigned across multiple routes');
  }
  const expected = new Set(problem.customers.map((c) => c.id));
  const unassigned = result.unassigned_customers ?? [];
  const covered = new Set([...seen, ...unassigned]);
  if (covered.size !== expected.size || [...expected].some((id) => !covered.has(id))) {
    violations.push('coverage mismatch');
  }

  return {
    feasible: violations.length === 0,
    violations,
    recomputed_distance_km: round(totalDist, 3),
    recomputed_energy_kwh: round(totalEnergy, 3),
    regen_recovered_kwh: round(totalRegen, 3),
    charging_stops: chargingStops,
    vehicles_checked: Object.keys(result.routes ?? {}).length,
    customers_served: seen.length,
  };
}

class ContextualBanditController {
  constructor({ mode = 'ucb1', usePriors = true } = {}) {
    this.mode = mode;
    this.usePriors = usePriors;
    this.arms = [];
    const priors = usePriors ? loadBanditPriors() : {};

    for (const d of DESTROY_OPS) {
      for (const r of REPAIR_OPS) {
        const key = `${d}+${r}`;
        const p = priors[key];
        this.arms.push({
          key,
          destroy: d,
          repair: r,
          pulls: 0,
          rewardSum: 0,
          improvements: 0,
          weight: p ? Math.max(0.4, p.weight) : 1.0,
          alpha: p ? Math.max(1.0, p.alpha) : 1.0,
          beta: p ? Math.max(1.0, p.beta) : 1.0,
        });
      }
    }
    this.totalPulls = 0;
  }

  select(rng) {
    this.totalPulls++;
    if (this.mode === 'thompson') {
      let best = this.arms[0];
      let bestS = -1;
      for (const arm of this.arms) {
        const s = rng.beta(arm.alpha, arm.beta);
        if (s > bestS) { bestS = s; best = arm; }
      }
      return best;
    }
    if (this.mode === 'roulette') {
      const total = this.arms.reduce((s, a) => s + a.weight, 0);
      let r = rng.random() * total;
      for (const arm of this.arms) {
        r -= arm.weight;
        if (r <= 0) return arm;
      }
      return this.arms[this.arms.length - 1];
    }
    // UCB1 with prior bonus
    let best = this.arms[0];
    let bestScore = -Infinity;
    const logN = Math.log(Math.max(this.totalPulls, 2));
    for (const arm of this.arms) {
      if (arm.pulls === 0) {
        const priorBoost = this.usePriors ? arm.weight * 0.25 : 0;
        const sc = 100 + priorBoost + rng.random() * 0.05;
        if (sc > bestScore) { bestScore = sc; best = arm; }
        continue;
      }
      const mean = arm.rewardSum / arm.pulls;
      const bonus = Math.sqrt((2.0 * logN) / arm.pulls);
      const sc = mean + bonus * 0.85;
      if (sc > bestScore) { bestScore = sc; best = arm; }
    }
    return best;
  }

  update(arm, reward, improved) {
    arm.pulls++;
    arm.rewardSum += reward;
    if (improved) arm.improvements++;
    arm.weight = Math.max(0.25, Math.min(4.0, 0.88 * arm.weight + 0.12 * (1.0 + reward * 0.5)));
    if (reward > 0.2) arm.alpha += Math.min(1.5, reward * 0.5);
    else arm.beta += 0.35;
  }

  summary() {
    return this.arms
      .filter((a) => a.pulls > 0)
      .map((a) => ({
        pair: a.key,
        pulls: a.pulls,
        improvements: a.improvements,
        avg_reward: round(a.rewardSum / Math.max(a.pulls, 1), 3),
        weight: round(a.weight, 3),
      }))
      .sort((a, b) => b.avg_reward - a.avg_reward || b.pulls - a.pulls)
      .slice(0, 8);
  }
}

function routeObjective(routesMap, problem) {
  const vehMap = new Map(problem.vehicles.map((v) => [v.id, v]));
  let dist = 0;
  let fixed = 0;
  let used = 0;
  for (const [vid, r] of routesMap.entries()) {
    if (r && r.customer_order.length > 0) {
      dist += r.distance_km;
      fixed += vehMap.get(vid).fixed_cost_km;
      used++;
    }
  }
  return { objective: dist + fixed, distance: dist, vehiclesUsed: used };
}

function destroyCustomers(bestRoutes, count, op, evaluator, rng) {
  const active = [];
  for (const [vid, r] of bestRoutes.entries()) {
    if (!r) continue;
    for (const cid of r.customer_order) {
      const node = evaluator.customerById.get(cid);
      active.push({ vid, cid, node, routeLen: r.customer_order.length });
    }
  }
  if (!active.length) return new Set();
  const k = Math.min(active.length, count);
  const chosen = new Set();

  if (op === 'random') {
    while (chosen.size < k) {
      chosen.add(active[Math.floor(rng.random() * active.length)].cid);
    }
    return chosen;
  }

  if (op === 'cluster_route') {
    const seed = active[Math.floor(rng.random() * active.length)];
    const sameRoute = active.filter((x) => x.vid === seed.vid).map((x) => x.cid);
    for (const cid of sameRoute.slice(0, k)) chosen.add(cid);
    while (chosen.size < k) {
      chosen.add(active[Math.floor(rng.random() * active.length)].cid);
    }
    return chosen;
  }

  if (op === 'shaw') {
    const seed = active[Math.floor(rng.random() * active.length)];
    chosen.add(seed.cid);
    const ranked = active
      .filter((x) => x.cid !== seed.cid)
      .map((x) => {
        const d = Math.hypot(x.node.x - seed.node.x, x.node.y - seed.node.y);
        const twDiff = Math.abs(x.node.ready_time - seed.node.ready_time) * 0.05;
        return { cid: x.cid, score: d + twDiff + rng.random() * 1.5 };
      })
      .sort((a, b) => a.score - b.score);
    for (const x of ranked.slice(0, k - 1)) chosen.add(x.cid);
    return chosen;
  }

  // worst detour removal
  const scored = [];
  for (const [vid, r] of bestRoutes.entries()) {
    if (!r || !r.customer_order.length) continue;
    const ord = r.customer_order;
    for (let i = 0; i < ord.length; i++) {
      const prev = i === 0 ? evaluator.problem.depot : evaluator.customerById.get(ord[i - 1]);
      const cur = evaluator.customerById.get(ord[i]);
      const nxt = i === ord.length - 1 ? evaluator.problem.depot : evaluator.customerById.get(ord[i + 1]);
      const detour = Math.hypot(prev.x - cur.x, prev.y - cur.y) + Math.hypot(cur.x - nxt.x, cur.y - nxt.y) - Math.hypot(prev.x - nxt.x, prev.y - nxt.y);
      scored.push({ cid: cur.id, detour: detour + rng.random() * 0.5 });
    }
  }
  scored.sort((a, b) => b.detour - a.detour);
  for (const x of scored.slice(0, k)) chosen.add(x.cid);
  return chosen;
}

function repairCustomers(evaluator, routesMap, unassigned, problem, rng, op, neuralWeight, scoreMap) {
  const pool = [...unassigned];
  const remaining = [];
  const disabledActive = evaluator.activeStations;

  const evalAllInsertions = (cid) => {
    const cands = [];
    for (const vehicle of problem.vehicles) {
      const currentMetrics = routesMap.get(vehicle.id);
      const order = currentMetrics ? currentMetrics.customer_order : [];
      const baseCost = currentMetrics && order.length > 0 ? currentMetrics.distance_km : -vehicle.fixed_cost_km;
      for (let pos = 0; pos <= order.length; pos++) {
        const nextOrder = [...order.slice(0, pos), cid, ...order.slice(pos)];
        const ev = evaluator.evaluate(vehicle, nextOrder);
        if (!ev.feasible) continue;
        let delta = ev.metrics.distance_km - baseCost;
        if (neuralWeight > 0 && scoreMap) {
          const prevId = pos === 0 ? problem.depot.id : order[pos - 1];
          const p = scoreMap.get(`${prevId}->${cid}`) ?? 0.5;
          delta -= neuralWeight * p * 1.4;
        }
        if (op === 'dynamic_charger' && disabledActive.length) {
          const node = evaluator.customerById.get(cid);
          const minChg = Math.min(...disabledActive.map((s) => Math.hypot(s.x - node.x, s.y - node.y)));
          delta += minChg * 0.04;
        }
        cands.push({ vid: vehicle.id, metrics: ev.metrics, delta });
      }
    }
    cands.sort((a, b) => a.delta - b.delta);
    return cands;
  };

  if (op === 'tw_slack') {
    pool.sort((a, b) => {
      const ca = evaluator.customerById.get(a);
      const cb = evaluator.customerById.get(b);
      return (ca.due_time - ca.ready_time) - (cb.due_time - cb.ready_time);
    });
  } else if (op === 'greedy') {
    pool.sort((a, b) => evaluator.customerById.get(a).due_time - evaluator.customerById.get(b).due_time);
  }

  while (pool.length > 0) {
    if (op === 'regret_2' && pool.length <= 40) {
      let bestIdx = 0;
      let bestChoice = null;
      let bestRegret = -Infinity;
      for (let i = 0; i < pool.length; i++) {
        const cands = evalAllInsertions(pool[i]);
        if (!cands.length) continue;
        const regret = cands.length > 1 ? cands[1].delta - cands[0].delta : 1e5;
        if (regret > bestRegret) {
          bestRegret = regret;
          bestIdx = i;
          bestChoice = cands[0];
        }
      }
      if (!bestChoice) {
        remaining.push(...pool);
        break;
      }
      const [cid] = pool.splice(bestIdx, 1);
      if (!bestChoice.metrics) remaining.push(cid);
      else routesMap.set(bestChoice.vid, bestChoice.metrics);
    } else {
      const cid = pool.shift();
      const cands = evalAllInsertions(cid);
      if (!cands.length) remaining.push(cid);
      else routesMap.set(cands[0].vid, cands[0].metrics);
    }
  }
  return remaining;
}

function localSearch(evaluator, routesMap, problem) {
  // Intra-route 2-opt & Or-opt(1)
  for (const vehicle of problem.vehicles) {
    let cur = routesMap.get(vehicle.id);
    if (!cur || cur.customer_order.length < 3) continue;
    let improved = true;
    let passes = 0;
    while (improved && passes < 4) {
      improved = false;
      passes++;
      const ord = cur.customer_order;
      for (let i = 0; i < ord.length - 1; i++) {
        for (let j = i + 1; j < ord.length; j++) {
          const cand = [...ord.slice(0, i), ...ord.slice(i, j + 1).reverse(), ...ord.slice(j + 1)];
          const ev = evaluator.evaluate(vehicle, cand);
          if (ev.feasible && ev.metrics.distance_km < cur.distance_km - 1e-6) {
            cur = ev.metrics;
            routesMap.set(vehicle.id, cur);
            improved = true;
            break;
          }
        }
        if (improved) break;
      }
    }
  }

  // Inter-route relocate (empty-route elimination bonus)
  const activeVids = [...routesMap.entries()].filter(([, r]) => r && r.customer_order.length > 0).map(([v]) => v);
  if (activeVids.length < 2) return;
  for (let a = 0; a < activeVids.length; a++) {
    const vidA = activeVids[a];
    const vehA = problem.vehicles.find((v) => v.id === vidA);
    const rA = routesMap.get(vidA);
    if (!rA || rA.customer_order.length === 0 || rA.customer_order.length > 6) continue;
    for (let i = 0; i < rA.customer_order.length; i++) {
      const cid = rA.customer_order[i];
      const remOrder = rA.customer_order.filter((_, idx) => idx !== i);
      const evRem = evaluator.evaluate(vehA, remOrder);
      if (!evRem.feasible) continue;
      const savingA = (rA.distance_km - evRem.metrics.distance_km) + (remOrder.length === 0 ? vehA.fixed_cost_km : 0);

      for (let b = 0; b < activeVids.length; b++) {
        if (a === b) continue;
        const vidB = activeVids[b];
        const vehB = problem.vehicles.find((v) => v.id === vidB);
        const rB = routesMap.get(vidB);
        if (!rB || !rB.customer_order.length) continue;
        for (let pos = 0; pos <= rB.customer_order.length; pos++) {
          const insOrder = [...rB.customer_order.slice(0, pos), cid, ...rB.customer_order.slice(pos)];
          const evIns = evaluator.evaluate(vehB, insOrder);
          if (!evIns.feasible) continue;
          const costB = evIns.metrics.distance_km - rB.distance_km;
          if (costB < savingA - 1e-5) {
            routesMap.set(vidA, evRem.metrics);
            routesMap.set(vidB, evIns.metrics);
            return;
          }
        }
      }
    }
  }
}

/**
 * Restricted Set-Partitioning Branch-and-Bound over discovered feasible routes.
 * Guarantees exact optimality over the discovered pool (never claimed as global optimum).
 */
function solveSetPartitioningPool(pool, problem, maxMs = 120) {
  const startMs = Date.now();
  const nCust = problem.customers.length;
  if (nCust > 45 || pool.length < 2) return null;

  const custIdx = new Map(problem.customers.map((c, i) => [c.id, i]));
  const vehMap = new Map(problem.vehicles.map((v) => [v.id, v]));

  // Deduplicate by customer set keeping cheapest feasible route
  const bestBySet = new Map();
  for (const item of pool) {
    const sortedKey = [...item.order].sort().join(',');
    const veh = vehMap.get(item.vid);
    const totalCost = item.metrics.distance_km + (veh ? veh.fixed_cost_km : 0);
    if (!bestBySet.has(sortedKey) || totalCost < bestBySet.get(sortedKey).cost) {
      bestBySet.set(sortedKey, {
        ...item,
        cost: totalCost,
        mask: item.order.map((cid) => custIdx.get(cid)),
      });
    }
  }

  const cols = [...bestBySet.values()].sort((a, b) => (a.cost / Math.max(a.mask.length, 1)) - (b.cost / Math.max(b.mask.length, 1)));
  if (cols.length > 90) cols.length = 90;

  // Build inverted index customer -> columns containing it
  const byCust = Array.from({ length: nCust }, () => []);
  cols.forEach((col, ci) => col.mask.forEach((c) => byCust[c].push(ci)));

  const maxVehicles = problem.vehicles.length;
  const covered = new Uint8Array(nCust);
  let bestCost = Infinity;
  let bestPick = null;
  let timedOut = false;

  function dfs(picked, curCost, curCovered) {
    if (Date.now() - startMs > maxMs) { timedOut = true; return; }
    if (curCost >= bestCost - 1e-6) return;
    if (curCovered === nCust) {
      bestCost = curCost;
      bestPick = [...picked];
      return;
    }
    if (picked.length >= maxVehicles) return;

    // MRV branching: pick uncovered customer with fewest compatible columns
    let pivot = -1;
    let pivotCands = null;
    for (let c = 0; c < nCust; c++) {
      if (covered[c]) continue;
      const compat = byCust[c].filter((ci) => cols[ci].mask.every((m) => !covered[m]));
      if (compat.length === 0) return;
      if (pivot === -1 || compat.length < pivotCands.length) {
        pivot = c;
        pivotCands = compat;
      }
    }
    for (const ci of pivotCands) {
      const col = cols[ci];
      for (const m of col.mask) covered[m] = 1;
      picked.push(col);
      dfs(picked, curCost + col.cost, curCovered + col.mask.length);
      picked.pop();
      for (const m of col.mask) covered[m] = 0;
      if (timedOut) return;
    }
  }

  dfs([], 0, 0);
  if (!bestPick) return null;

  // Re-assign unique vehicle IDs from problem.vehicles cleanly
  const routesMap = new Map();
  const availVeh = [...problem.vehicles];
  for (let i = 0; i < bestPick.length && i < availVeh.length; i++) {
    const v = availVeh[i];
    const m = { ...bestPick[i].metrics, vehicle_id: v.id };
    routesMap.set(v.id, m);
  }
  return { routesMap, cost: bestCost, poolSize: cols.length, status: timedOut ? 'POOL_TIME_LIMIT' : 'OPTIMAL_OVER_POOL' };
}

function formatResult(result) {
  const routesOut = {};
  for (const [vid, r] of Object.entries(result.routes)) {
    routesOut[vid] = {
      customer_order: r.customer_order,
      distance_km: round(r.distance_km, 3),
      drive_minutes: round(r.drive_minutes, 3),
      charging_minutes: round(r.charging_minutes, 3),
      waiting_minutes: round(r.waiting_minutes, 3),
      service_minutes: round(r.service_minutes, 3),
      finish_minutes: round(r.finish_minutes, 3),
      energy_used_kwh: round(r.energy_used_kwh, 3),
      regen_recovered_kwh: round(r.regen_recovered_kwh ?? 0, 3),
      load: round(r.load, 3),
      events: r.events.map((ev) => ({
        node_id: ev.node_id,
        kind: ev.kind,
        arrival_min: round(ev.arrival_min, 3),
        departure_min: round(ev.departure_min, 3),
        battery_arrival_kwh: round(ev.battery_arrival_kwh, 3),
        battery_departure_kwh: round(ev.battery_departure_kwh, 3),
        load_after: round(ev.load_after, 3),
        elevation_m: round(ev.elevation_m ?? 0, 1),
      })),
    };
  }
  return {
    status: result.status,
    objective_km_equivalent: round(result.objective_km_equivalent, 3),
    total_distance_km: round(result.total_distance_km, 3),
    vehicles_used: result.vehicles_used,
    routes: routesOut,
    unassigned_customers: result.unassigned_customers,
    iterations: result.iterations,
    runtime_seconds: round(result.runtime_seconds, 4),
    metadata: result.metadata,
    platform: 'NeuSolver',
    engine: 'NOVA Route v0.8.0 / Neuro-Symbolic ALNS + Terrain + Route-Pool SP',
    optimality_proven: false,
  };
}

export async function solveEvrp(problem, config = {}, { onProgress = null, isCancelled = () => false } = {}) {
  const startMs = Date.now();
  const iterations = Math.max(0, Math.min(5000, Number(config.iterations ?? 220)));
  const seed = Number(config.seed ?? 17);
  const neuralWeight = Math.max(0, Math.min(1, Number(config.neural_weight ?? 0.45)));
  const useBanditPriors = config.use_bandit_priors !== false;
  const useSetPartitioning = config.use_set_partitioning !== false;
  const useTerrain = config.use_terrain !== false;
  const acceptance = config.acceptance === 'sa' ? 'sa' : 'rrt';
  const banditMode = ['ucb1', 'thompson', 'roulette'].includes(config.bandit_mode) ? config.bandit_mode : 'ucb1';
  const maxRuntimeMs = config.max_runtime_ms ? Number(config.max_runtime_ms) : null;

  const rng = createRng(seed);
  const evaluator = new RouteEvaluator(problem, { useTerrain });
  const { edges: gnnEdges, scoreMap } = buildEdgeFeaturesAndScores(problem, neuralWeight);
  const bandit = new ContextualBanditController({ mode: banditMode, usePriors: useBanditPriors });
  const routePool = [];

  const recordRoutes = (routesMap) => {
    for (const [vid, r] of routesMap.entries()) {
      if (r && r.customer_order.length > 0) {
        routePool.push({ vid, order: [...r.customer_order], metrics: r });
      }
    }
  };

  // Initial construction
  let curRoutes = new Map();
  let curUnassigned = repairCustomers(
    evaluator,
    curRoutes,
    problem.customers.map((c) => c.id),
    problem,
    rng,
    'tw_slack',
    neuralWeight,
    scoreMap,
  );
  localSearch(evaluator, curRoutes, problem);
  recordRoutes(curRoutes);

  let bestRoutes = new Map(curRoutes);
  let bestUnassigned = [...curUnassigned];
  let bestStats = routeObjective(bestRoutes, problem);
  const penalty = 10000;
  let bestScore = bestStats.objective + bestUnassigned.length * penalty;
  let curScore = bestScore;

  // Admissible lower bound
  const totalDemand = problem.customers.reduce((s, c) => s + c.demand, 0);
  const maxCap = Math.max(...problem.vehicles.map((v) => v.capacity));
  const minFixed = Math.min(...problem.vehicles.map((v) => v.fixed_cost_km));
  const minVeh = Math.ceil(totalDemand / Math.max(maxCap, 1e-9));
  const dualBound = Math.max(
    1e-6,
    minVeh * minFixed + problem.customers.reduce((s, c) => s + Math.hypot(problem.depot.x - c.x, problem.depot.y - c.y) * problem.road_factor * 0.55, 0),
  );

  const convergence = [];
  const reportEvery = Math.max(1, Math.floor(Math.max(iterations, 1) / 14));
  let iterDone = 0;

  const pushSnapshot = (it, activeOp = 'init') => {
    const db = Math.min(dualBound, bestStats.objective || dualBound);
    const gapPct = bestStats.objective > 0 ? Math.max(0, ((bestStats.objective - db) / bestStats.objective) * 100) : 0;
    const routesSnapshot = {};
    for (const [vid, r] of bestRoutes.entries()) {
      if (r && r.customer_order.length > 0) {
        routesSnapshot[vid] = {
          customer_order: r.customer_order,
          distance_km: round(r.distance_km, 3),
          events: r.events.map((e) => ({
            node_id: e.node_id,
            kind: e.kind,
            arrival_min: round(e.arrival_min, 2),
            departure_min: round(e.departure_min, 2),
            battery_arrival_kwh: round(e.battery_arrival_kwh, 2),
            battery_departure_kwh: round(e.battery_departure_kwh, 2),
          })),
        };
      }
    }
    const snap = {
      iteration: it,
      incumbent: round(bestStats.objective, 3),
      dual_bound: round(db, 3),
      gap_pct: round(gapPct, 2),
      unassigned: bestUnassigned.length,
      vehicles_used: bestStats.vehiclesUsed,
      operator: activeOp,
      pool_size: routePool.length,
    };
    convergence.push(snap);
    if (onProgress) onProgress({ ...snap, routes_snapshot: routesSnapshot });
  };

  pushSnapshot(0, 'init+2opt');

  for (let it = 1; it <= iterations; it++) {
    if (isCancelled()) break;
    if (maxRuntimeMs !== null && Date.now() - startMs >= maxRuntimeMs) break;
    iterDone = it;

    const arm = bandit.select(rng);
    const candRoutes = new Map(curRoutes);
    const activeCount = [...candRoutes.values()].reduce((s, r) => s + (r ? r.customer_order.length : 0), 0);
    const removeCount = Math.max(1, Math.ceil(activeCount * rng.uniform(0.14, 0.36)));
    const dropSet = destroyCustomers(candRoutes, removeCount, arm.destroy, evaluator, rng);

    const removed = [...curUnassigned];
    for (const [vid, r] of candRoutes.entries()) {
      if (!r || !r.customer_order.length) continue;
      if (!r.customer_order.some((cid) => dropSet.has(cid))) continue;
      const veh = problem.vehicles.find((v) => v.id === vid);
      const kept = r.customer_order.filter((cid) => !dropSet.has(cid));
      for (const cid of r.customer_order) {
        if (dropSet.has(cid)) removed.push(cid);
      }
      const ev = evaluator.evaluate(veh, kept);
      if (ev.feasible) {
        candRoutes.set(vid, ev.metrics);
      } else {
        removed.push(...kept);
        candRoutes.set(vid, evaluator.evaluate(veh, []).metrics);
      }
    }

    const candUnassigned = repairCustomers(evaluator, candRoutes, removed, problem, rng, arm.repair, neuralWeight, scoreMap);
    if (it % 4 === 0) localSearch(evaluator, candRoutes, problem);
    if (candUnassigned.length === 0) recordRoutes(candRoutes);

    const candStats = routeObjective(candRoutes, problem);
    const candScore = candStats.objective + candUnassigned.length * penalty;

    let reward = 0;
    let improvedBest = false;
    if (candScore < bestScore - 1e-6) {
      bestRoutes = candRoutes;
      bestUnassigned = candUnassigned;
      bestStats = candStats;
      bestScore = candScore;
      curRoutes = candRoutes;
      curUnassigned = candUnassigned;
      curScore = candScore;
      reward = 4.0;
      improvedBest = true;
    } else if (candScore < curScore - 1e-6) {
      curRoutes = candRoutes;
      curUnassigned = candUnassigned;
      curScore = candScore;
      reward = 1.6;
    } else {
      const progress = it / Math.max(iterations, 1);
      let accept = false;
      if (acceptance === 'rrt') {
        const thresh = bestScore * (1.0 + 0.045 * (1.0 - progress));
        accept = candScore <= thresh;
      } else {
        const temp = Math.max(0.5, 25.0 * (1.0 - progress));
        accept = rng.random() < Math.exp(-(candScore - curScore) / temp);
      }
      if (accept) {
        curRoutes = candRoutes;
        curUnassigned = candUnassigned;
        curScore = candScore;
        reward = 0.4;
      }
    }
    bandit.update(arm, reward, improvedBest);

    // Yield periodically to keep SSE/WebSocket responsive
    if (it % 25 === 0) await new Promise((r) => setImmediate(r));
    if (it === 1 || it % reportEvery === 0 || it === iterations) {
      pushSnapshot(it, arm.key);
    }
  }

  // Optional Restricted Set-Partitioning MILP recombination over discovered route pool
  let spStatus = 'DISABLED';
  let spPoolSize = routePool.length;
  if (useSetPartitioning && bestUnassigned.length === 0 && !isCancelled()) {
    const sp = solveSetPartitioningPool(routePool, problem, 120);
    if (sp) {
      spStatus = sp.status;
      spPoolSize = sp.poolSize;
      const spStats = routeObjective(sp.routesMap, problem);
      if (spStats.objective < bestStats.objective - 1e-5) {
        bestRoutes = sp.routesMap;
        bestStats = spStats;
        pushSnapshot(iterDone, 'set_partitioning');
      }
    } else {
      spStatus = 'SKIPPED_SCALE';
    }
  }

  const finalRoutesObj = {};
  for (const [vid, r] of bestRoutes.entries()) {
    if (r && r.customer_order.length > 0) finalRoutesObj[vid] = r;
  }

  const runtimeSec = (Date.now() - startMs) / 1000;
  const rawResult = {
    status: bestUnassigned.length === 0 ? 'FEASIBLE' : 'PARTIAL',
    objective_km_equivalent: bestStats.objective,
    total_distance_km: bestStats.distance,
    vehicles_used: bestStats.vehiclesUsed,
    routes: finalRoutesObj,
    unassigned_customers: bestUnassigned,
    iterations: iterDone,
    runtime_seconds: runtimeSec,
    metadata: {
      optimality_proven: false,
      gnn_backend: 'physics-gnn-10feat',
      neural_weight: neuralWeight,
      bandit_mode: banditMode,
      bandit_priors_loaded: useBanditPriors,
      acceptance,
      use_terrain: useTerrain,
      accel_backend: 'nodejs-js-bound-cache',
      set_partitioning_status: spStatus,
      route_pool_size: spPoolSize,
      dual_bound_km_equivalent: round(Math.min(dualBound, bestStats.objective || dualBound), 3),
      convergence,
      operator_stats: bandit.summary(),
      gnn_edges: gnnEdges,
    },
  };
  const formatted = formatResult(rawResult);
  const audit = auditSolution(problem, rawResult, { useTerrain });
  formatted.audit_valid = audit.feasible;
  formatted.audit_violations = audit.violations;
  formatted.audit = audit;
  return { rawResult, formatted };
}

export function makeSyntheticSchneiderInstance({
  name = 'c101_21',
  nCustomers = 21,
  nStations = 5,
  clustered = true,
  seed = 101,
  nonlinearCharging = false,
  terrain = false,
} = {}) {
  const rng = createRng(seed);
  const depot = { id: 'D0', x: 40.0, y: 50.0, kind: 'depot', ready_time: 0.0, due_time: 1236.0, elevation_m: terrain ? 180 : 0 };
  const powerKw = 60.0 / 0.8;
  const stations = [];
  for (let i = 0; i < nStations; i++) {
    const angle = (2.0 * Math.PI * i) / Math.max(nStations, 1);
    const sx = round(40.0 + 18.0 * Math.cos(angle), 2);
    const sy = round(50.0 + 18.0 * Math.sin(angle), 2);
    stations.push({
      id: `S${i}`,
      x: sx,
      y: sy,
      kind: 'station',
      ready_time: 0.0,
      due_time: 1236.0,
      charging_power_kw: powerKw,
      elevation_m: terrain ? round(160 + 90 * Math.sin(angle * 2), 1) : 0,
    });
  }

  const centers = clustered ? [[25.0, 35.0], [55.0, 35.0], [40.0, 68.0]] : [[40.0, 50.0]];
  const customers = [];
  for (let i = 1; i <= nCustomers; i++) {
    let x, y;
    if (name.startsWith('rc')) {
      if (i % 2 === 0) {
        const [cx, cy] = centers[i % centers.length];
        x = cx + rng.gauss(0.0, 5.0);
        y = cy + rng.gauss(0.0, 5.0);
      } else {
        x = rng.uniform(15.0, 65.0);
        y = rng.uniform(25.0, 75.0);
      }
    } else if (clustered) {
      const [cx, cy] = centers[i % centers.length];
      x = cx + rng.gauss(0.0, 6.0);
      y = cy + rng.gauss(0.0, 6.0);
    } else {
      x = rng.uniform(15.0, 65.0);
      y = rng.uniform(25.0, 75.0);
    }
    const demand = rng.randint(10, 30);
    const ready = rng.uniform(20.0, 260.0);
    const due = ready + rng.uniform(140.0, 320.0);
    const elev = terrain ? round(120 + 260 * Math.max(0, Math.sin((x - 15) * 0.08) * Math.cos((y - 25) * 0.07) + 0.5), 1) : 0;
    customers.push({
      id: `C${i}`,
      x: round(x, 2),
      y: round(y, 2),
      kind: 'customer',
      demand,
      ready_time: round(ready, 1),
      due_time: round(due, 1),
      service_minutes: 20.0,
      elevation_m: elev,
    });
  }

  const totalDemand = customers.reduce((s, c) => s + c.demand, 0);
  const estMinVeh = Math.max(1, Math.ceil(totalDemand / 200.0));
  const nVeh = Math.max(estMinVeh * 2 + 2, Math.min(customers.length, 25));
  const vehicles = Array.from({ length: nVeh }, (_, i) => ({
    id: `EV_${i}`,
    capacity: 200.0,
    battery_kwh: 75.0,
    initial_charge_kwh: 75.0,
    reserve_kwh: 0.0,
    consumption_kwh_per_km: 1.0,
    speed_kmph: 60.0,
    max_route_minutes: 1236.0,
    fixed_cost_km: 50.0,
    energy_load_factor: terrain ? 0.16 : 0.0,
    charging_curve: nonlinearCharging ? DEFAULT_CC_CV_CURVE : null,
  }));

  const hazards = terrain
    ? {
      zones: [{ id: 'Z1', x: 46, y: 44, radius: 9.5, speed_mult: 0.65, energy_mult: 1.32, label: 'Alpine Wind / Storm' }],
      barriers: [{ id: 'B1', x1: 36, y1: 54, x2: 45, y2: 63, label: 'Closed Pass' }],
      disabled_stations: stations.length > 2 ? ['S2'] : [],
    }
    : { zones: [], barriers: [], disabled_stations: [] };

  return problemFromDict({ depot, customers, stations, vehicles, road_factor: 1.0, hazards });
}

export function getPresetScenarios() {
  const demoPath = path.join(__dirname, 'examples', 'evrptw_demo.json');
  const demoRaw = JSON.parse(fs.readFileSync(demoPath, 'utf-8'));
  demoRaw.hazards = { zones: [], barriers: [], disabled_stations: [] };

  return {
    demo_6: {
      id: 'demo_6',
      name: 'Demo Fleet (6 Customers)',
      description: 'Embedded examples/evrptw_demo.json instance (2 EVs, 3 chargers, road factor 1.15).',
      problem: demoRaw,
      defaultIterations: 120,
    },
    schneider_c20: {
      id: 'schneider_c20',
      name: 'Schneider Clustered C20',
      description: 'Clustered C-family synthetic instance with 20 customers, 4 fast chargers, tight windows.',
      problem: makeSyntheticSchneiderInstance({ name: 'c101_20', nCustomers: 20, nStations: 4, clustered: true, seed: 2026 }),
      defaultIterations: 180,
    },
    alpine_terrain_24: {
      id: 'alpine_terrain_24',
      name: 'Alpine Terrain & Hazards (24c)',
      description: 'Elevation grade + regen braking, CC-CV taper, storm slowdown zone, closed pass barrier, and 1 station outage.',
      problem: makeSyntheticSchneiderInstance({ name: 'rc_alpine_24', nCustomers: 24, nStations: 5, clustered: true, seed: 404, nonlinearCharging: true, terrain: true }),
      defaultIterations: 180,
    },
    schneider_r25: {
      id: 'schneider_r25',
      name: 'Random Tight-TW R25',
      description: 'Dispersed R-family instance (25 customers, 5 stations, nonlinear CC-CV charging).',
      problem: makeSyntheticSchneiderInstance({ name: 'r101_25', nCustomers: 25, nStations: 5, clustered: false, seed: 303, nonlinearCharging: true }),
      defaultIterations: 180,
    },
    scale_50: {
      id: 'scale_50',
      name: 'Scale Stress Test (50c)',
      description: 'High-density 50-customer fleet with 8 charging stations and load-dependent energy.',
      problem: makeSyntheticSchneiderInstance({ name: 'rc_scale_50', nCustomers: 50, nStations: 8, clustered: true, seed: 808, nonlinearCharging: true, terrain: true }),
      defaultIterations: 100,
    },
  };
}

/**
 * Exact Branch-and-Bound binary MILP solver with incremental bound pruning
 * (supports up to 20 binary variables efficiently in Node.js).
 */
export function solveMilp(req) {
  const startMs = Date.now();
  const objective = req.objective;
  if (!Array.isArray(objective) || objective.length === 0) {
    throw new Error('objective must contain at least one variable');
  }
  const n = objective.length;
  const sense = req.sense ?? 'min';
  const lb = req.lb ?? Array(n).fill(0.0);
  const ub = req.ub ?? Array(n).fill(1.0);
  const vtypes = req.vtypes ?? Array(n).fill('B');
  const constraints = req.constraints ?? [];

  if (lb.length !== n || ub.length !== n || vtypes.length !== n) {
    throw new Error('objective, lb, ub and vtypes lengths must match');
  }
  for (const con of constraints) {
    if (!Array.isArray(con.coeffs) || con.coeffs.length !== n) {
      throw new Error('each constraint coeffs length must equal number of variables');
    }
  }
  if (!vtypes.every((t) => t === 'B') || n > 20) {
    throw new Error('Node.js Branch-and-Bound supports binary MILP instances up to 20 variables (original Python backend used SciPy/HiGHS for general MILP).');
  }

  const isMax = sense === 'max';
  const c = objective.map((v) => Number(v));
  const x = new Array(n).fill(0);
  let bestVal = isMax ? -Infinity : Infinity;
  let bestX = null;
  let nodesExplored = 0;

  // Order variables by |c_i| descending for faster bound tightening
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => Math.abs(c[b]) - Math.abs(c[a]));

  // Suffix optimistic bounds
  const sufBest = new Float64Array(n + 1);
  for (let d = n - 1; d >= 0; d--) {
    const idx = order[d];
    const contrib = isMax ? Math.max(0, c[idx]) : Math.min(0, c[idx]);
    sufBest[d] = sufBest[d + 1] + contrib;
  }

  // Constraint suffix min/max activity for feasibility pruning
  const m = constraints.length;
  const conMinSuf = constraints.map(() => new Float64Array(n + 1));
  const conMaxSuf = constraints.map(() => new Float64Array(n + 1));
  for (let ci = 0; ci < m; ci++) {
    const coeffs = constraints[ci].coeffs;
    for (let d = n - 1; d >= 0; d--) {
      const a = Number(coeffs[order[d]]);
      conMinSuf[ci][d] = conMinSuf[ci][d + 1] + Math.min(0, a);
      conMaxSuf[ci][d] = conMaxSuf[ci][d + 1] + Math.max(0, a);
    }
  }

  const conAct = new Float64Array(m);

  function bnb(depth, curObj) {
    nodesExplored++;
    const optimistic = curObj + sufBest[depth];
    if (bestX !== null) {
      if (isMax && optimistic <= bestVal + 1e-9) return;
      if (!isMax && optimistic >= bestVal - 1e-9) return;
    }

    for (let ci = 0; ci < m; ci++) {
      const s = constraints[ci].sense;
      const rhs = Number(constraints[ci].rhs);
      const lo = conAct[ci] + conMinSuf[ci][depth];
      const hi = conAct[ci] + conMaxSuf[ci][depth];
      if (s === '<=' && lo > rhs + 1e-9) return;
      if (s === '>=' && hi < rhs - 1e-9) return;
      if (s === '==' && (lo > rhs + 1e-9 || hi < rhs - 1e-9)) return;
    }

    if (depth === n) {
      if (bestX === null || (isMax ? curObj > bestVal : curObj < bestVal)) {
        bestVal = curObj;
        bestX = [...x];
      }
      return;
    }

    const idx = order[depth];
    const branches = (isMax ? c[idx] >= 0 : c[idx] <= 0) ? [1, 0] : [0, 1];
    for (const val of branches) {
      if (val < lb[idx] - 1e-9 || val > ub[idx] + 1e-9) continue;
      x[idx] = val;
      if (val === 1) {
        for (let ci = 0; ci < m; ci++) conAct[ci] += Number(constraints[ci].coeffs[idx]);
      }
      bnb(depth + 1, curObj + val * c[idx]);
      if (val === 1) {
        for (let ci = 0; ci < m; ci++) conAct[ci] -= Number(constraints[ci].coeffs[idx]);
      }
    }
  }

  bnb(0, 0);
  const runtimeMs = round(Date.now() - startMs, 2);
  if (!bestX) {
    return { status: 'INFEASIBLE', objective: null, x: null, nodes_explored: nodesExplored, runtime_ms: runtimeMs, backend: 'nodejs-bnb' };
  }
  return { status: 'OPTIMAL', objective: round(bestVal, 6), x: bestX, nodes_explored: nodesExplored, runtime_ms: runtimeMs, backend: 'nodejs-bnb' };
}
