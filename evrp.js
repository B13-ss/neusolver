/**
 * NeuSolver v0.9.0 (NOVA Route) — Neuro-Symbolic EVRPTW-NL + First-Principles Longitudinal
 * Vehicle Dynamics + Real-World Lat/Lon + Risk-Aware Pareto Guidance + Bandit ALNS +
 * Route-Pool Set-Partitioning + Independent Auditor + Branch-and-Bound MILP.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_PHYSICS_PARAMS,
  buildNeuroSymbolicGuidance,
  computeLongitudinalArcPhysics,
  computePhysicsEdgeMatrices,
  finiteMatrixToJson,
  haversineKm,
  normalizePhysicsParams,
  projectLatLonToKm,
  usableBatteryFraction,
} from './physics.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const MAX_CACHE_ENTRIES = 25000;

function boundedSet(map, key, val) {
  if (map.size >= MAX_CACHE_ENTRIES) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
  }
  map.set(key, val);
}

function nodeDistKm(a, b) {
  if (
    a && b &&
    Number.isFinite(a.lat) && Number.isFinite(a.lon) &&
    Number.isFinite(b.lat) && Number.isFinite(b.lon)
  ) {
    return haversineKm(a.lat, a.lon, b.lat, b.lon);
  }
  return Math.hypot(a.x - b.x, a.y - b.y);
}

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

function normalizeNode(raw, defaultKind, originGeo = null) {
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
  const hasLatLon = raw.lat !== undefined && raw.lat !== null && raw.lon !== undefined && raw.lon !== null;
  let lat = null;
  let lon = null;
  let x = Number(raw.x);
  let y = Number(raw.y);
  if (hasLatLon) {
    lat = Number(raw.lat);
    lon = Number(raw.lon);
    if (!Number.isFinite(lat) || lat < -90 || lat > 90 || !Number.isFinite(lon) || lon < -180 || lon > 180) {
      throw new Error(`Invalid lat/lon on node ${raw.id}`);
    }
    if (originGeo) {
      const proj = projectLatLonToKm(lat, lon, originGeo.lat, originGeo.lon);
      x = round(proj.x, 4);
      y = round(proj.y, 4);
    } else if (!Number.isFinite(x) || !Number.isFinite(y)) {
      x = 0;
      y = 0;
    }
  }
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
  if (!Number.isFinite(elevation_m)) {
    throw new Error(`Invalid elevation_m on node ${raw.id}`);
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
  const out = {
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
  if (hasLatLon) {
    out.lat = lat;
    out.lon = lon;
  }
  return out;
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

function normalizeHazards(raw = {}, originGeo = null) {
  const zones = Array.isArray(raw?.zones)
    ? raw.zones.map((z, idx) => {
      const hasLatLon = z.lat !== undefined && z.lat !== null && z.lon !== undefined && z.lon !== null;
      let x = Number(z.x);
      let y = Number(z.y);
      let lat = null;
      let lon = null;
      if (hasLatLon) {
        lat = Number(z.lat);
        lon = Number(z.lon);
        if (originGeo && Number.isFinite(lat) && Number.isFinite(lon)) {
          const proj = projectLatLonToKm(lat, lon, originGeo.lat, originGeo.lon);
          x = round(proj.x, 4);
          y = round(proj.y, 4);
        }
      }
      const out = {
        id: String(z.id ?? `Z${idx + 1}`),
        x,
        y,
        radius: Math.max(0.5, Number(z.radius_km ?? z.radius ?? 3.0)),
        speed_mult: Math.max(0.2, Math.min(1.0, Number(z.speed_mult ?? 0.65))),
        energy_mult: Math.max(1.0, Math.min(2.5, Number(z.energy_mult ?? 1.28))),
        label: String(z.label ?? 'Storm / Congestion'),
      };
      if (hasLatLon && Number.isFinite(lat) && Number.isFinite(lon)) {
        out.lat = lat;
        out.lon = lon;
      }
      return out;
    }).filter((z) => Number.isFinite(z.x) && Number.isFinite(z.y))
    : [];

  const barriers = Array.isArray(raw?.barriers)
    ? raw.barriers.map((b, idx) => {
      const hasLatLon =
        b.lat1 !== undefined && b.lat1 !== null &&
        b.lon1 !== undefined && b.lon1 !== null &&
        b.lat2 !== undefined && b.lat2 !== null &&
        b.lon2 !== undefined && b.lon2 !== null;
      let x1 = Number(b.x1);
      let y1 = Number(b.y1);
      let x2 = Number(b.x2);
      let y2 = Number(b.y2);
      const out = {
        id: String(b.id ?? `B${idx + 1}`),
        x1,
        y1,
        x2,
        y2,
        label: String(b.label ?? 'Road Closure'),
      };
      if (hasLatLon) {
        const lat1 = Number(b.lat1);
        const lon1 = Number(b.lon1);
        const lat2 = Number(b.lat2);
        const lon2 = Number(b.lon2);
        if (originGeo && [lat1, lon1, lat2, lon2].every(Number.isFinite)) {
          const p1 = projectLatLonToKm(lat1, lon1, originGeo.lat, originGeo.lon);
          const p2 = projectLatLonToKm(lat2, lon2, originGeo.lat, originGeo.lon);
          out.x1 = round(p1.x, 4);
          out.y1 = round(p1.y, 4);
          out.x2 = round(p2.x, 4);
          out.y2 = round(p2.y, 4);
          out.lat1 = lat1;
          out.lon1 = lon1;
          out.lat2 = lat2;
          out.lon2 = lon2;
        }
      }
      return out;
    }).filter((b) => [b.x1, b.y1, b.x2, b.y2].every(Number.isFinite))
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
  const depotHasGeo =
    data.depot.lat !== undefined && data.depot.lat !== null &&
    data.depot.lon !== undefined && data.depot.lon !== null;
  const coord_mode = data.coord_mode === 'latlon' || depotHasGeo ? 'latlon' : 'planar';
  let originGeo = null;
  if (coord_mode === 'latlon') {
    const lat0 = Number(data.depot.lat);
    const lon0 = Number(data.depot.lon);
    if (!Number.isFinite(lat0) || lat0 < -90 || lat0 > 90 || !Number.isFinite(lon0) || lon0 < -180 || lon0 > 180) {
      throw new Error('latlon coord_mode requires valid depot lat/lon');
    }
    originGeo = { lat: lat0, lon: lon0 };
  }

  const depot = normalizeNode(data.depot, 'depot', originGeo);
  const customers = data.customers.map((c) => normalizeNode(c, 'customer', originGeo));
  const stations = (data.stations ?? []).map((s) => normalizeNode(s, 'station', originGeo));
  const vehicles = data.vehicles.map((v) => normalizeVehicle(v));
  const road_factor = Number(data.road_factor ?? 1.15);
  const hazards = normalizeHazards(data.hazards ?? {}, originGeo);
  const physics_params = data.physics_params ? normalizePhysicsParams(data.physics_params) : null;

  if (depot.kind !== 'depot') throw new Error("depot must have kind='depot'");
  if (!vehicles.length) throw new Error('At least one vehicle is required');
  if (!Number.isFinite(road_factor) || road_factor < 1) throw new Error('road_factor must be >= 1.0');
  if (customers.some((n) => n.kind !== 'customer')) throw new Error("All customers must have kind='customer'");
  if (stations.some((n) => n.kind !== 'station')) throw new Error("All stations must have kind='station'");

  const ids = [depot.id, ...customers.map((n) => n.id), ...stations.map((n) => n.id)];
  if (new Set(ids).size !== ids.length) throw new Error('Node IDs must be globally unique');
  const vIds = vehicles.map((v) => v.id);
  if (new Set(vIds).size !== vIds.length) throw new Error('Vehicle IDs must be unique');
  for (const c of customers) {
    if (c.demand <= 0) throw new Error(`Customer ${c.id} must have positive demand`);
  }

  const out = { depot, customers, stations, vehicles, road_factor, hazards, coord_mode };
  if (physics_params) out.physics_params = physics_params;
  return out;
}

export function resolvePhysicsParams(problem, overrides = {}) {
  const wantsLongitudinal =
    overrides.use_longitudinal_physics === true ||
    (overrides.use_longitudinal_physics === undefined && (
      problem?.physics_params != null ||
      overrides.physics_params != null ||
      overrides.ambient_temp_c !== undefined ||
      overrides.wind_headwind_kmh !== undefined
    ));
  if (!wantsLongitudinal) return null;
  const merged = {
    ...DEFAULT_PHYSICS_PARAMS,
    ...(problem?.physics_params ?? {}),
    ...(overrides.physics_params ?? {}),
  };
  if (overrides.ambient_temp_c !== undefined && overrides.ambient_temp_c !== null) {
    merged.ambient_temp_c = Number(overrides.ambient_temp_c);
  }
  if (overrides.wind_headwind_kmh !== undefined && overrides.wind_headwind_kmh !== null) {
    merged.wind_headwind_kmh = Number(overrides.wind_headwind_kmh);
  }
  return normalizePhysicsParams(merged);
}

export function getEffectiveBatteryKwh(vehicle, physicsParams) {
  if (!physicsParams) return vehicle.battery_kwh;
  const frac = usableBatteryFraction(physicsParams.ambient_temp_c, physicsParams);
  return Math.max(vehicle.reserve_kwh + 1.0, vehicle.battery_kwh * frac);
}

export function computeArcHazard(a, b, hazards = null) {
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
  let stormSeverity = 0.0;
  for (const z of hz.zones ?? []) {
    if (distPointToSeg(z.x, z.y, a.x, a.y, b.x, b.y) <= z.radius) {
      speedMult = Math.min(speedMult, z.speed_mult);
      energyMult = Math.max(energyMult, z.energy_mult);
      stormSeverity = Math.max(stormSeverity, Math.max(0, Math.min(1, 1.0 - z.speed_mult)));
    }
  }
  return { blocked, speedMult, energyMult, stormSeverity };
}

export function computeArcPhysics(
  a,
  b,
  remainingLoad,
  vehicle,
  roadFactor,
  hazards = null,
  useTerrain = true,
  physicsParams = null,
  soc = 0.8,
) {
  const km = nodeDistKm(a, b) * roadFactor;
  if (km <= 0) {
    return { km: 0, blocked: false, speedMult: 1, energyMult: 1, stormSeverity: 0, kwh: 0, regenKwh: 0, hvacKwh: 0, travelMin: 0, grade: 0, effectiveSpeedKmph: vehicle.speed_kmph };
  }

  const { blocked, speedMult, energyMult, stormSeverity } = computeArcHazard(a, b, hazards);

  if (physicsParams) {
    const deliveredFrac = Math.max(0, Math.min(1, 1.0 - Math.max(0, remainingLoad) / Math.max(vehicle.capacity, 1e-6)));
    const arc = computeLongitudinalArcPhysics({
      distKm: km,
      baseSpeedKmph: vehicle.speed_kmph,
      elevFromM: useTerrain ? (a.elevation_m ?? 0) : 0,
      elevToM: useTerrain ? (b.elevation_m ?? 0) : 0,
      curvatureKmInv: 0.0,
      stormSeverity,
      blocked,
      params: physicsParams,
      payloadDeliveredFrac: deliveredFrac,
      soc,
    });
    return {
      km,
      blocked: arc.blocked,
      speedMult,
      energyMult,
      stormSeverity,
      kwh: arc.energy_kwh,
      regenKwh: arc.regen_kwh,
      hvacKwh: arc.hvac_kwh,
      travelMin: arc.time_min,
      grade: arc.slope_pct,
      effectiveSpeedKmph: arc.effective_speed_kmph,
    };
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
  return { km, blocked, speedMult, energyMult, stormSeverity, kwh, regenKwh, hvacKwh: 0, travelMin, grade, effectiveSpeedKmph: effectiveSpeed };
}

/**
 * 10-feature Physics-GNN edge probability scorer (mirrors v3 edge feature design).
 * Returns normalized probabilities [0, 1] per arc for heatmap visualization and repair guidance.
 */
export function buildEdgeFeaturesAndScores(problem, neuralWeight = 0.45, physicsParams = null) {
  const nodes = [problem.depot, ...problem.customers];
  const n = nodes.length;
  const v0 = problem.vehicles[0];
  const disabledSet = new Set(problem.hazards?.disabled_stations ?? []);
  const activeStations = problem.stations.filter((s) => !disabledSet.has(s.id));
  const effBatt = getEffectiveBatteryKwh(v0, physicsParams);

  let maxDist = 1e-6;
  const rawDist = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const d = nodeDistKm(nodes[i], nodes[j]) * problem.road_factor;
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
      const phys = computeArcPhysics(a, b, v0.capacity * 0.5, v0, problem.road_factor, problem.hazards, true, physicsParams, 0.8);
      const distNorm = phys.km / maxDist;
      const earliestDep = a.ready_time + a.service_minutes;
      const twSlack = b.kind === 'depot'
        ? 1.0
        : Math.max(-1.0, Math.min(1.0, (b.due_time - (earliestDep + phys.travelMin)) / 240.0));
      const twInfeasible = b.kind !== 'depot' && earliestDep + phys.travelMin > b.due_time + 1e-6;
      const energyRatio = phys.kwh / Math.max(effBatt - v0.reserve_kwh, 1e-6);
      const demandRatio = b.demand / Math.max(v0.capacity, 1e-6);
      const chargerProx = activeStations.length
        ? Math.min(...activeStations.map((s) => nodeDistKm(b, s))) / maxDist
        : 1.0;
      const bearingSim = (a.x * b.x + a.y * b.y) / (Math.max(Math.hypot(a.x, a.y) * Math.hypot(b.x, b.y), 1e-6));
      const depotAff = (a.kind === 'depot' || b.kind === 'depot') ? 1.0 : 0.0;

      if (phys.blocked || twInfeasible) {
        rowScores.push({ from: a.id, to: b.id, prob: 0.0, blocked: phys.blocked, twInfeasible });
        scoreMap.set(`${a.id}->${b.id}`, 0.0);
        continue;
      }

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

/**
 * Shared v0.9.0 Risk-Aware Neuro-Symbolic Guidance builder used by both
 * `POST /v1/neuro_guidance` and `solveEvrp`.
 */
export function computeProblemGuidance(problem, config = {}) {
  const nodes = [problem.depot, ...problem.customers, ...problem.stations];
  const n = nodes.length;
  const v0 = problem.vehicles[0];
  const disabledSet = new Set(problem.hazards?.disabled_stations ?? []);
  const physicsParams = resolvePhysicsParams(problem, {
    use_longitudinal_physics: true,
    physics_params: config.physics_params,
    ambient_temp_c: config.ambient_temp_c,
    wind_headwind_kmh: config.wind_headwind_kmh,
  });

  const distKm = Array.from({ length: n }, () => new Array(n).fill(0.0));
  const elevM = nodes.map((nd) => nd.elevation_m ?? 0.0);
  const stormZones = [];
  const blockedEdges = [];
  const offlineStations = [];

  for (let i = 0; i < n; i++) {
    if (nodes[i].kind === 'station' && disabledSet.has(nodes[i].id)) {
      offlineStations.push(i);
    }
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      distKm[i][j] = nodeDistKm(nodes[i], nodes[j]) * problem.road_factor;
      const hz = computeArcHazard(nodes[i], nodes[j], problem.hazards);
      if (hz.blocked) blockedEdges.push([i, j]);
      if (hz.stormSeverity > 0) stormZones.push([i, j, hz.stormSeverity]);
    }
  }

  const physicsMatrices = computePhysicsEdgeMatrices({
    distKm,
    baseSpeedKmph: v0.speed_kmph,
    elevM,
    ambientTempC: physicsParams.ambient_temp_c,
    windHeadwindKmh: physicsParams.wind_headwind_kmh,
    stormZones,
    blockedEdges,
    offlineStations,
    params: physicsParams,
    payloadDeliveredFrac: 0.5,
    soc: 0.8,
  });

  const { scoreMap } = buildEdgeFeaturesAndScores(problem, Number(config.neural_weight ?? 0.45), physicsParams);
  const baseProbMatrix = Array.from({ length: n }, () => new Array(n).fill(0.0));
  let maxDist = 1e-6;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (distKm[i][j] > maxDist) maxDist = distKm[i][j];
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j || physicsMatrices.blocked_mask[i][j]) continue;
      const mapped = scoreMap.get(`${nodes[i].id}->${nodes[j].id}`);
      if (mapped !== undefined) {
        baseProbMatrix[i][j] = mapped;
      } else {
        // Fallback probability for station arcs
        const dNorm = distKm[i][j] / maxDist;
        baseProbMatrix[i][j] = 1 / (1 + Math.exp(2.6 * dNorm - 0.6));
      }
    }
  }

  const guidance = buildNeuroSymbolicGuidance({
    nodes,
    distKm,
    baseProbMatrix,
    stormSeverityMatrix: physicsMatrices.storm_severity,
    blockedMask: physicsMatrices.blocked_mask,
    physicsMatrices,
    riskAversion: Number(config.risk_aversion ?? 0.6),
    nEnsemble: Math.max(4, Math.min(32, Number(config.n_ensemble ?? 12))),
    dropout: Math.max(0, Math.min(0.5, Number(config.dropout ?? 0.15))),
    maxLabels: Math.max(2, Math.min(12, Number(config.max_labels ?? 6))),
    nScenarios: Math.max(8, Math.min(96, Number(config.n_scenarios ?? 48))),
    nKeepScenarios: Math.max(2, Math.min(8, Number(config.n_keep_scenarios ?? 4))),
    seed: Number(config.seed ?? 17),
  });

  return {
    node_ids: nodes.map((nd) => nd.id),
    ambient_temp_c: physicsParams.ambient_temp_c,
    wind_headwind_kmh: physicsParams.wind_headwind_kmh,
    risk_aversion: Number(config.risk_aversion ?? 0.6),
    ...guidance,
    physics_summary: {
      usable_battery_frac: guidance.usable_battery_frac,
      effective_battery_kwh: round(getEffectiveBatteryKwh(v0, physicsParams), 2),
      time_min: finiteMatrixToJson(physicsMatrices.time_min, 2),
      energy_kwh: finiteMatrixToJson(physicsMatrices.energy_kwh, 3),
    },
  };
}

export class RouteEvaluator {
  constructor(problem, { useTerrain = true, physicsParams = null } = {}) {
    this.problem = problem;
    this.useTerrain = useTerrain;
    this.physicsParams = physicsParams;
    this.usableBatteryFrac = physicsParams ? usableBatteryFraction(physicsParams.ambient_temp_c, physicsParams) : 1.0;
    this.disabledStations = new Set(problem.hazards?.disabled_stations ?? []);
    this.activeStations = problem.stations.filter((s) => !this.disabledStations.has(s.id));
    this.customerById = new Map(problem.customers.map((c) => [c.id, c]));
    this.nodeById = new Map([
      [problem.depot.id, problem.depot],
      ...problem.customers.map((c) => [c.id, c]),
      ...problem.stations.map((s) => [s.id, s]),
    ]);
    this._pathCache = new Map();
    this._baseBoundCache = new Map();
  }

  effectiveBatteryKwh(vehicle) {
    return getEffectiveBatteryKwh(vehicle, this.physicsParams);
  }

  arc(a, b, remainingLoad, vehicle, soc = 0.8) {
    return computeArcPhysics(
      a,
      b,
      remainingLoad,
      vehicle,
      this.problem.road_factor,
      this.problem.hazards,
      this.useTerrain,
      this.physicsParams,
      soc,
    );
  }

  _hasZeroLoadPath(start, target, vehicle) {
    const key = `${vehicle.id}|${start.id}|${target.id}`;
    if (this._baseBoundCache.has(key)) return this._baseBoundCache.get(key);
    const usable = this.effectiveBatteryKwh(vehicle) - vehicle.reserve_kwh;
    const direct = this.arc(start, target, 0, vehicle, 0.0);
    if (!direct.blocked && direct.kwh <= usable + 1e-9) {
      boundedSet(this._baseBoundCache, key, true);
      return true;
    }
    if (!this.activeStations.length) {
      boundedSet(this._baseBoundCache, key, false);
      return false;
    }
    const seen = new Set([start.id]);
    const q = [start];
    const nodes = [...this.activeStations, target];
    while (q.length) {
      const cur = q.shift();
      for (const nxt of nodes) {
        if (seen.has(nxt.id)) continue;
        const p = this.arc(cur, nxt, 0, vehicle, 0.0);
        if (p.blocked || p.kwh > usable + 1e-9) continue;
        if (nxt.id === target.id) {
          boundedSet(this._baseBoundCache, key, true);
          return true;
        }
        seen.add(nxt.id);
        q.push(nxt);
      }
    }
    boundedSet(this._baseBoundCache, key, false);
    return false;
  }

  chargingPath(start, target, availableKwh, vehicle, nextTarget = null, remainingLoad = 0, soc = 0.8) {
    if (availableKwh + 1e-9 < 0) return null;
    if (!this._hasZeroLoadPath(start, target, vehicle)) return null;

    const useExactCache = vehicle.energy_load_factor === 0.0 && !this.useTerrain && !this.physicsParams;
    const key = `${vehicle.id}|${start.id}|${target.id}|${Math.round(availableKwh * 1e3)}|${nextTarget ? nextTarget.id : ''}`;
    if (useExactCache && this._pathCache.has(key)) return this._pathCache.get(key);

    const effBatt = this.effectiveBatteryKwh(vehicle);
    const usable = effBatt - vehicle.reserve_kwh;
    const direct = this.arc(start, target, remainingLoad, vehicle, soc);
    const directFeasible = !direct.blocked && direct.kwh <= availableKwh + 1e-9;
    let directHasEscape = true;
    if (directFeasible && nextTarget && target.kind !== 'depot') {
      const nextAvail = availableKwh - direct.kwh;
      const nextSoc = Math.max(0, Math.min(1, (nextAvail + vehicle.reserve_kwh) / effBatt));
      directHasEscape = this.chargingPath(
        target,
        nextTarget,
        nextAvail,
        vehicle,
        null,
        Math.max(0, remainingLoad - target.demand),
        nextSoc,
      ) !== null;
    }
    if (directFeasible && directHasEscape) {
      const res = [target];
      if (useExactCache) boundedSet(this._pathCache, key, res);
      return res;
    }
    if (!this.activeStations.length) {
      if (useExactCache) boundedSet(this._pathCache, key, null);
      return null;
    }

    const best = new Map();
    const prev = new Map();
    const visited = new Set();
    const queue = [];

    for (const st of this.activeStations) {
      const leg = this.arc(start, st, remainingLoad, vehicle, soc);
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
        if (useExactCache) boundedSet(this._pathCache, key, pathOut);
        return pathOut;
      }
      for (const nextNode of candidates) {
        if (nextNode.id === node.id || visited.has(nextNode.id)) continue;
        // Departing a station after full charge to effectiveBatteryKwh -> soc = 1.0
        const leg = this.arc(node, nextNode, remainingLoad, vehicle, 1.0);
        if (leg.blocked || leg.kwh > usable + 1e-9) continue;
        const cand = distSoFar + leg.km;
        if (cand + 1e-9 < (best.get(nextNode.id) ?? Infinity)) {
          best.set(nextNode.id, cand);
          prev.set(nextNode.id, node.id);
          queue.push([cand, nextNode]);
        }
      }
    }
    if (useExactCache) boundedSet(this._pathCache, key, null);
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

    const effBatt = this.effectiveBatteryKwh(vehicle);
    let current = this.problem.depot;
    let battery = Math.min(vehicle.initial_charge_kwh, effBatt);
    let timeMin = 0;
    let distanceKm = 0;
    let driveMin = 0;
    let chargeMin = 0;
    let waitMin = 0;
    let serviceMin = 0;
    let energyUsed = 0;
    let regenRecovered = 0;
    let hvacUsed = 0;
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
      const curSoc = Math.max(0, Math.min(1, battery / effBatt));
      const pathNodes = this.chargingPath(current, target, battery - vehicle.reserve_kwh, vehicle, nextTarget, remainingLoad, curSoc);
      if (!pathNodes) {
        return { feasible: false, reason: `battery/charger/barrier path unavailable: ${current.id}->${target.id}` };
      }
      for (const wp of pathNodes) {
        const legSoc = Math.max(0, Math.min(1, battery / effBatt));
        const leg = this.arc(current, wp, remainingLoad, vehicle, legSoc);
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
        hvacUsed += leg.hvacKwh ?? 0;
        battery = arrivalBattery;

        if (wp.kind === 'station') {
          if (this.disabledStations.has(wp.id)) {
            return { feasible: false, reason: `station outage violated at ${wp.id}` };
          }
          const arrivalTime = timeMin;
          const dur = ccCvChargingMinutes(battery, effBatt, effBatt, wp.charging_power_kw, vehicle.charging_curve);
          timeMin += dur;
          chargeMin += dur;
          events.push({
            node_id: wp.id,
            kind: 'charge',
            arrival_min: arrivalTime,
            departure_min: timeMin,
            battery_arrival_kwh: arrivalBattery,
            battery_departure_kwh: effBatt,
            load_after: delivered,
            elevation_m: wp.elevation_m ?? 0,
            hazard_mult: leg.energyMult,
          });
          battery = effBatt;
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
        hvac_energy_kwh: hvacUsed,
        load,
        events,
      },
    };
  }
}

export function auditSolution(problem, result, { tol = 1e-4, useTerrain = true, physicsParams = null } = {}) {
  const effPhysics = physicsParams ?? (problem?.physics_params ?? null);
  const usableFrac = effPhysics ? usableBatteryFraction(effPhysics.ambient_temp_c, effPhysics) : 1.0;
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
  let totalHvac = 0;
  let chargingStops = 0;

  for (const [vid, r] of Object.entries(result.routes ?? {})) {
    const vehicle = vehMap.get(vid);
    if (!vehicle) {
      violations.push(`unknown vehicle in result: ${vid}`);
      continue;
    }
    if (!r.customer_order || !r.customer_order.length) continue;

    if (!Number.isFinite(r.distance_km) || !Number.isFinite(r.energy_used_kwh)) {
      violations.push(`[${vid}] non-finite reported route distance or energy`);
      continue;
    }

    const effBatt = getEffectiveBatteryKwh(vehicle, effPhysics);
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
    if (
      !Number.isFinite(prevEv.departure_min) ||
      !Number.isFinite(prevEv.battery_departure_kwh)
    ) {
      violations.push(`[${vid}] non-finite initial event values`);
      continue;
    }
    if (prevEv.battery_departure_kwh > effBatt + tol) {
      violations.push(`[${vid}] initial battery exceeds cold-derated capacity at ${prevEv.node_id}`);
    }

    let delivered = 0;
    let remaining = totalLoad;
    let calcDist = 0;
    let calcEnergy = 0;
    let calcRegen = 0;
    let calcHvac = 0;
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
      if (
        !Number.isFinite(ev.arrival_min) ||
        !Number.isFinite(ev.departure_min) ||
        !Number.isFinite(ev.battery_arrival_kwh) ||
        !Number.isFinite(ev.battery_departure_kwh)
      ) {
        violations.push(`[${vid}] non-finite event telemetry at ${ev.node_id}`);
        prevEv = ev;
        prevNode = node;
        continue;
      }
      const legSoc = Math.max(0, Math.min(1, prevEv.battery_departure_kwh / effBatt));
      const leg = computeArcPhysics(
        prevNode,
        node,
        remaining,
        vehicle,
        problem.road_factor,
        problem.hazards,
        useTerrain,
        effPhysics,
        legSoc,
      );
      calcDist += leg.km;
      calcEnergy += leg.kwh;
      calcRegen += leg.regenKwh;
      calcHvac += leg.hvacKwh ?? 0;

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
      if (ev.battery_departure_kwh > effBatt + tol) {
        violations.push(`[${vid}] battery overcharged at ${ev.node_id} (effective cap ${effBatt.toFixed(2)} kWh)`);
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
          effBatt,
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
    totalHvac += calcHvac;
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
    hvac_energy_kwh: round(totalHvac, 3),
    usable_battery_frac: round(usableFrac, 4),
    longitudinal_physics: effPhysics !== null,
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
        const d = nodeDistKm(x.node, seed.node);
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
      const detour = nodeDistKm(prev, cur) + nodeDistKm(cur, nxt) - nodeDistKm(prev, nxt);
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
          const minChg = Math.min(...disabledActive.map((s) => nodeDistKm(s, node)));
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
      hvac_energy_kwh: round(r.hvac_energy_kwh ?? 0, 3),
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
    engine: 'NOVA Route v0.9.0 / Longitudinal Physics + Risk-Aware Neuro-Symbolic ALNS',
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
  const useParetoGuidance = config.use_pareto_guidance === true;
  const riskAversion = Math.max(0, Math.min(1, Number(config.risk_aversion ?? 0.6)));
  const acceptance = config.acceptance === 'sa' ? 'sa' : 'rrt';
  const banditMode = ['ucb1', 'thompson', 'roulette'].includes(config.bandit_mode) ? config.bandit_mode : 'ucb1';
  const maxRuntimeMs = config.max_runtime_ms ? Number(config.max_runtime_ms) : null;
  const physicsParams = resolvePhysicsParams(problem, config);

  const rng = createRng(seed);
  const evaluator = new RouteEvaluator(problem, { useTerrain, physicsParams });
  const { edges: gnnEdges, scoreMap } = buildEdgeFeaturesAndScores(problem, neuralWeight, physicsParams);

  let riskSummary = null;
  let effectiveScoreMap = scoreMap;
  if (useParetoGuidance) {
    const guidance = computeProblemGuidance(problem, {
      physics_params: physicsParams ?? undefined,
      ambient_temp_c: config.ambient_temp_c,
      wind_headwind_kmh: config.wind_headwind_kmh,
      risk_aversion: riskAversion,
      neural_weight: neuralWeight,
      seed,
    });
    riskSummary = {
      cvar_90: guidance.cvar_90,
      mean_epistemic_std: guidance.mean_epistemic_std,
      max_epistemic_std: guidance.max_epistemic_std,
      scenario_weights: guidance.scenario_weights,
      expected_storm_severity: guidance.expected_storm_severity,
      tracked_storm_corridors: guidance.tracked_storm_corridors,
      usable_battery_frac: guidance.usable_battery_frac,
    };
    const blendedMap = new Map(scoreMap);
    const ids = guidance.node_ids;
    for (let i = 0; i < ids.length; i++) {
      for (let j = 0; j < ids.length; j++) {
        if (i === j) continue;
        const sc = guidance.raw_edge_scores[i][j];
        if (sc !== null) blendedMap.set(`${ids[i]}->${ids[j]}`, sc);
      }
    }
    effectiveScoreMap = blendedMap;
  }

  const bandit = new ContextualBanditController({ mode: banditMode, usePriors: useBanditPriors });
  const routePool = [];

  const recordRoutes = (routesMap) => {
    for (const [vid, r] of routesMap.entries()) {
      if (r && r.customer_order.length > 0) {
        routePool.push({ vid, order: [...r.customer_order], metrics: r });
      }
    }
  };

  let curRoutes = new Map();
  let curUnassigned = repairCustomers(
    evaluator,
    curRoutes,
    problem.customers.map((c) => c.id),
    problem,
    rng,
    'tw_slack',
    neuralWeight,
    effectiveScoreMap,
  );
  localSearch(evaluator, curRoutes, problem);
  recordRoutes(curRoutes);

  let bestRoutes = new Map(curRoutes);
  let bestUnassigned = [...curUnassigned];
  let bestStats = routeObjective(bestRoutes, problem);
  const penalty = 10000;
  let bestScore = bestStats.objective + bestUnassigned.length * penalty;
  let curScore = bestScore;

  const totalDemand = problem.customers.reduce((s, c) => s + c.demand, 0);
  const maxCap = Math.max(...problem.vehicles.map((v) => v.capacity));
  const minFixed = Math.min(...problem.vehicles.map((v) => v.fixed_cost_km));
  const minVeh = Math.ceil(totalDemand / Math.max(maxCap, 1e-9));
  const dualBound = Math.max(
    1e-6,
    minVeh * minFixed + problem.customers.reduce((s, c) => s + nodeDistKm(problem.depot, c) * problem.road_factor * 0.55, 0),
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

    const candUnassigned = repairCustomers(evaluator, candRoutes, removed, problem, rng, arm.repair, neuralWeight, effectiveScoreMap);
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
      longitudinal_physics: physicsParams !== null,
      coord_mode: problem.coord_mode ?? 'planar',
      ambient_temp_c: physicsParams ? physicsParams.ambient_temp_c : null,
      wind_headwind_kmh: physicsParams ? physicsParams.wind_headwind_kmh : null,
      usable_battery_frac: round(evaluator.usableBatteryFrac, 4),
      risk_aversion: useParetoGuidance ? riskAversion : null,
      cvar_90: riskSummary ? riskSummary.cvar_90 : null,
      risk_summary: riskSummary,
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
  const audit = auditSolution(problem, rawResult, { useTerrain, physicsParams });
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

export function makeBavariaAlpsGeoInstance() {
  const depot = { id: 'D_MUC', lat: 48.1351, lon: 11.5820, kind: 'depot', ready_time: 0, due_time: 960, elevation_m: 519 };
  const customers = [
    { id: 'C_STA', lat: 47.9972, lon: 11.3408, kind: 'customer', demand: 25, ready_time: 20, due_time: 420, service_minutes: 15, elevation_m: 587 },
    { id: 'C_WEI', lat: 47.8403, lon: 11.1422, kind: 'customer', demand: 30, ready_time: 45, due_time: 480, service_minutes: 18, elevation_m: 563 },
    { id: 'C_GAP', lat: 47.4917, lon: 11.0955, kind: 'customer', demand: 35, ready_time: 100, due_time: 620, service_minutes: 25, elevation_m: 708 },
    { id: 'C_MIT', lat: 47.4422, lon: 11.2611, kind: 'customer', demand: 20, ready_time: 110, due_time: 660, service_minutes: 18, elevation_m: 913 },
    { id: 'C_TOL', lat: 47.7604, lon: 11.5567, kind: 'customer', demand: 28, ready_time: 40, due_time: 490, service_minutes: 15, elevation_m: 658 },
    { id: 'C_TEG', lat: 47.7119, lon: 11.7583, kind: 'customer', demand: 22, ready_time: 60, due_time: 540, service_minutes: 15, elevation_m: 747 },
    { id: 'C_ROS', lat: 47.8561, lon: 12.1289, kind: 'customer', demand: 32, ready_time: 40, due_time: 510, service_minutes: 20, elevation_m: 446 },
    { id: 'C_ERD', lat: 48.3069, lon: 11.9069, kind: 'customer', demand: 20, ready_time: 30, due_time: 460, service_minutes: 15, elevation_m: 463 },
    { id: 'C_FRE', lat: 48.4028, lon: 11.7489, kind: 'customer', demand: 26, ready_time: 35, due_time: 470, service_minutes: 15, elevation_m: 448 },
    { id: 'C_FFB', lat: 48.1778, lon: 11.2556, kind: 'customer', demand: 24, ready_time: 20, due_time: 430, service_minutes: 15, elevation_m: 517 },
  ];
  const stations = [
    { id: 'S_PEN', lat: 47.7510, lon: 11.3740, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 596 },
    { id: 'S_MUR', lat: 47.6766, lon: 11.2017, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 120, elevation_m: 690 },
    { id: 'S_WEY', lat: 47.8780, lon: 11.7975, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 670 },
    { id: 'S_FSW', lat: 48.2700, lon: 11.6100, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 480 },
  ];
  const vehicles = Array.from({ length: 4 }, (_, i) => ({
    id: `ALP_${i + 1}`,
    capacity: 120,
    battery_kwh: 185,
    initial_charge_kwh: 165,
    reserve_kwh: 14,
    consumption_kwh_per_km: 0.72,
    speed_kmph: 78,
    max_route_minutes: 840,
    fixed_cost_km: 45,
    energy_load_factor: 0.14,
    charging_curve: DEFAULT_CC_CV_CURVE,
  }));
  const hazards = {
    zones: [
      { id: 'Z_FOEHN', lat: 47.63, lon: 11.42, radius_km: 16.0, speed_mult: 0.62, energy_mult: 1.35, label: 'Alpine Snow Squall' },
    ],
    barriers: [
      { id: 'B_PASS', lat1: 47.55, lon1: 11.22, lat2: 47.62, lon2: 11.39, label: 'Avalanche Road Closure' },
    ],
    disabled_stations: [],
  };
  return problemFromDict({
    depot,
    customers,
    stations,
    vehicles,
    road_factor: 1.18,
    coord_mode: 'latlon',
    hazards,
    physics_params: {
      ...DEFAULT_PHYSICS_PARAMS,
      ambient_temp_c: -4.0,
      wind_headwind_kmh: 18.0,
      mass_empty_kg: 5200,
      payload_kg: 2200,
      cd: 0.42,
      frontal_area_m2: 5.8,
      regen_power_kw: 140,
    },
  });
}

export function makeCarpathiansGeoInstance() {
  const depot = { id: 'D_OTP', lat: 44.4268, lon: 26.1025, kind: 'depot', ready_time: 0, due_time: 960, elevation_m: 85 };
  const customers = [
    { id: 'C_PLO', lat: 44.9367, lon: 26.0129, kind: 'customer', demand: 26, ready_time: 30, due_time: 480, service_minutes: 15, elevation_m: 150 },
    { id: 'C_CMP', lat: 45.1282, lon: 25.7381, kind: 'customer', demand: 22, ready_time: 60, due_time: 520, service_minutes: 15, elevation_m: 445 },
    { id: 'C_SIN', lat: 45.3500, lon: 25.5500, kind: 'customer', demand: 30, ready_time: 100, due_time: 620, service_minutes: 20, elevation_m: 860 },
    { id: 'C_PRD', lat: 45.5050, lon: 25.5767, kind: 'customer', demand: 28, ready_time: 120, due_time: 680, service_minutes: 22, elevation_m: 1033 },
    { id: 'C_BV', lat: 45.6579, lon: 25.6012, kind: 'customer', demand: 34, ready_time: 140, due_time: 740, service_minutes: 25, elevation_m: 600 },
    { id: 'C_TGV', lat: 44.9254, lon: 25.4567, kind: 'customer', demand: 24, ready_time: 40, due_time: 520, service_minutes: 16, elevation_m: 280 },
    { id: 'C_BUZ', lat: 45.1500, lon: 26.8233, kind: 'customer', demand: 25, ready_time: 55, due_time: 560, service_minutes: 18, elevation_m: 95 },
    { id: 'C_PIT', lat: 44.8565, lon: 24.8692, kind: 'customer', demand: 28, ready_time: 60, due_time: 600, service_minutes: 20, elevation_m: 287 },
  ];
  const stations = [
    { id: 'S_PLO', lat: 44.9400, lon: 26.0600, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 152 },
    { id: 'S_COM', lat: 45.2528, lon: 25.6361, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 120, elevation_m: 580 },
    { id: 'S_GAI', lat: 44.7186, lon: 25.3186, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 192 },
    { id: 'S_URZ', lat: 44.7167, lon: 26.6333, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 120, elevation_m: 60 },
  ];
  const vehicles = Array.from({ length: 4 }, (_, i) => ({
    id: `CAR_${i + 1}`,
    capacity: 110,
    battery_kwh: 220,
    initial_charge_kwh: 190,
    reserve_kwh: 16,
    consumption_kwh_per_km: 0.78,
    speed_kmph: 76,
    max_route_minutes: 900,
    fixed_cost_km: 48,
    energy_load_factor: 0.14,
    charging_curve: DEFAULT_CC_CV_CURVE,
  }));
  const hazards = {
    zones: [
      { id: 'Z_PASS', lat: 45.40, lon: 25.60, radius_km: 20.0, speed_mult: 0.58, energy_mult: 1.4, label: 'Prahova Valley Blizzard' },
    ],
    barriers: [],
    disabled_stations: ['S_COM'],
  };
  return problemFromDict({
    depot,
    customers,
    stations,
    vehicles,
    road_factor: 1.22,
    coord_mode: 'latlon',
    hazards,
    physics_params: {
      ...DEFAULT_PHYSICS_PARAMS,
      ambient_temp_c: -6.0,
      wind_headwind_kmh: 22.0,
      mass_empty_kg: 5800,
      payload_kg: 2600,
      cd: 0.48,
      frontal_area_m2: 6.4,
      regen_power_kw: 140,
    },
  });
}

export function getPresetScenarios() {
  const demoPath = path.join(__dirname, 'examples', 'evrptw_demo.json');
  const demoRaw = JSON.parse(fs.readFileSync(demoPath, 'utf-8'));
  demoRaw.hazards = { zones: [], barriers: [], disabled_stations: [] };
  const demoProblem = problemFromDict(demoRaw);

  return {
    bavaria_alps_geo: {
      id: 'bavaria_alps_geo',
      name: 'Munich -> Bavarian Alps (Real Geo)',
      description: 'Live Lat/Lon corridor with Haversine routing, -4°C cold derate, headwind, alpine grades, snow squall, and avalanche pass closure.',
      problem: makeBavariaAlpsGeoInstance(),
      defaultIterations: 150,
    },
    carpathians_corridor_geo: {
      id: 'carpathians_corridor_geo',
      name: 'Bucharest -> Carpathians (Real Geo)',
      description: 'Live Lat/Lon mountain pass corridor with -6°C cold derate, Prahova blizzard, and S_COM station outage.',
      problem: makeCarpathiansGeoInstance(),
      defaultIterations: 150,
    },
    demo_6: {
      id: 'demo_6',
      name: 'Demo Fleet (6 Customers)',
      description: 'Embedded examples/evrptw_demo.json instance (2 EVs, 3 chargers, road factor 1.15).',
      problem: demoProblem,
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
