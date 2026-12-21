/**
 * NeuSolver v1.1.0 (NOVA Route) — Core domain models, validation, coordinate
 * geometry helpers, RNG, bandit priors loader, and CC-CV charging taper.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_PHYSICS_PARAMS,
  haversineKm,
  normalizePhysicsParams,
  projectLatLonToKm,
  usableBatteryFraction,
} from '../../physics.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const REPO_ROOT = path.resolve(__dirname, '..', '..');

export const MAX_CACHE_ENTRIES = 25000;

export const VEHICLE_MODES = ['ev_truck', 'ice_truck', 'cargo_plane', 'drone'];
export const INFRA_NODE_KINDS = ['station', 'fuel_station', 'airport', 'drone_hub', 'transfer_hub'];
export const ALL_NODE_KINDS = ['depot', 'customer', ...INFRA_NODE_KINDS];

export const DESTROY_OPS = ['shaw', 'worst', 'cluster_route', 'random'];
export const REPAIR_OPS = ['regret_2', 'tw_slack', 'dynamic_charger', 'greedy'];

export const DEFAULT_CC_CV_CURVE = [
  [0.0, 1.0],
  [0.80, 1.0],
  [0.90, 0.55],
  [0.95, 0.35],
  [1.00, 0.20],
];

export const round = (val, digits = 3) => {
  if (!Number.isFinite(val)) return val;
  const f = 10 ** digits;
  return Math.round(val * f) / f;
};

export function boundedSet(map, key, val) {
  if (map.size >= MAX_CACHE_ENTRIES) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
  }
  map.set(key, val);
}

export function nodeDistKm(a, b) {
  if (
    a && b &&
    Number.isFinite(a.lat) && Number.isFinite(a.lon) &&
    Number.isFinite(b.lat) && Number.isFinite(b.lon)
  ) {
    return haversineKm(a.lat, a.lon, b.lat, b.lon);
  }
  return Math.hypot((a?.x ?? 0) - (b?.x ?? 0), (a?.y ?? 0) - (b?.y ?? 0));
}

export function bearingDeg(a, b) {
  if (
    a && b &&
    Number.isFinite(a.lat) && Number.isFinite(a.lon) &&
    Number.isFinite(b.lat) && Number.isFinite(b.lon)
  ) {
    const rad = Math.PI / 180;
    const lat1 = a.lat * rad;
    const lat2 = b.lat * rad;
    const dLon = (b.lon - a.lon) * rad;
    const y = Math.sin(dLon) * Math.cos(lat2);
    const x = Math.cos(lat1) * Math.sin(lat2) - Math.sin(lat1) * Math.cos(lat2) * Math.cos(dLon);
    return ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
  }
  const dx = (b.x ?? 0) - (a.x ?? 0);
  const dy = (b.y ?? 0) - (a.y ?? 0);
  if (Math.hypot(dx, dy) < 1e-12) return 90;
  // Treat +x as East (90°), +y as North (0°)
  return ((Math.atan2(dx, dy) * 180) / Math.PI + 360) % 360;
}

export function headingDirection(bearing) {
  const b = ((bearing % 360) + 360) % 360;
  return b >= 0 && b < 180 ? 'east' : 'west';
}

export function isAerialMode(mode) {
  return mode === 'cargo_plane' || mode === 'drone';
}

export function isFuelMode(mode) {
  return mode === 'ice_truck' || mode === 'cargo_plane';
}

export function isGroundMode(mode) {
  return !isAerialMode(mode);
}

export function vehicleCanServeCustomer(vehicle, customer) {
  if (!vehicle || !customer) return false;
  const mode = vehicle.mode ?? 'ev_truck';
  if (customer.required_mode) {
    return mode === customer.required_mode;
  }
  if (Array.isArray(customer.allowed_modes) && customer.allowed_modes.length > 0) {
    return customer.allowed_modes.includes(mode);
  }
  if (mode === 'cargo_plane') {
    return customer.airport === true;
  }
  return true;
}

export function isStationCompatible(vehicle, station) {
  const mode = vehicle?.mode ?? 'ev_truck';
  if (!station) return false;
  if (station.kind === 'transfer_hub') {
    if (Array.isArray(station.allowed_modes) && station.allowed_modes.length > 0) {
      return station.allowed_modes.includes(mode);
    }
    return true;
  }
  if (mode === 'ice_truck') return station.kind === 'fuel_station';
  if (mode === 'cargo_plane') return station.kind === 'airport';
  if (mode === 'drone') return station.kind === 'drone_hub' || station.kind === 'station';
  return station.kind === 'station';
}

export function getVehicleHomeNode(vehicle, problem, nodeById) {
  if (vehicle?.home_node_id && nodeById?.has(vehicle.home_node_id)) {
    return nodeById.get(vehicle.home_node_id);
  }
  return problem.depot;
}

export function projectWindAlongBearing(jetStreamKmh, bearing) {
  // Global westerly jet stream blows from West -> East (heading 90°).
  // Eastbound flight gets tailwind (>0), Westbound flight gets headwind (<0).
  const rad = ((bearing - 90) * Math.PI) / 180;
  return jetStreamKmh * Math.cos(rad);
}

export function interpolatePosition(a, b, frac) {
  const t = Math.max(0, Math.min(1, frac));
  if (
    a && b &&
    Number.isFinite(a.lat) && Number.isFinite(a.lon) &&
    Number.isFinite(b.lat) && Number.isFinite(b.lon)
  ) {
    return {
      lat: a.lat + (b.lat - a.lat) * t,
      lon: a.lon + (b.lon - a.lon) * t,
      x: (a.x ?? 0) + ((b.x ?? 0) - (a.x ?? 0)) * t,
      y: (a.y ?? 0) + ((b.y ?? 0) - (a.y ?? 0)) * t,
    };
  }
  return {
    x: (a.x ?? 0) + ((b.x ?? 0) - (a.x ?? 0)) * t,
    y: (a.y ?? 0) + ((b.y ?? 0) - (a.y ?? 0)) * t,
  };
}

let CACHED_BANDIT_PRIORS = null;
export function loadBanditPriors(priorsPath = path.join(REPO_ROOT, 'data', 'bandit_priors.json')) {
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
export function createRng(seed = 17) {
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

export function distPointToSeg(px, py, ax, ay, bx, by) {
  const vx = bx - ax;
  const vy = by - ay;
  const lenSq = vx * vx + vy * vy;
  if (lenSq <= 1e-12) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / lenSq));
  return Math.hypot(px - (ax + t * vx), py - (ay + t * vy));
}

export function segmentsIntersect(ax, ay, bx, by, cx, cy, dx, dy) {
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

export function normalizeNode(raw, defaultKind, originGeo = null) {
  if (!raw || typeof raw !== 'object') {
    throw new Error(`Invalid ${defaultKind} node`);
  }
  const kind = raw.kind ?? defaultKind;
  if (!raw.id || typeof raw.id !== 'string') {
    throw new Error('Node id must not be empty');
  }
  if (!ALL_NODE_KINDS.includes(kind)) {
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
  const refuel_rate_lpm = raw.refuel_rate_lpm === undefined || raw.refuel_rate_lpm === null
    ? null
    : Number(raw.refuel_rate_lpm);
  const turnaround_minutes = raw.turnaround_minutes === undefined || raw.turnaround_minutes === null
    ? null
    : Number(raw.turnaround_minutes);
  const swap_minutes = raw.swap_minutes === undefined || raw.swap_minutes === null
    ? null
    : Number(raw.swap_minutes);
  const transfer_minutes = raw.transfer_minutes === undefined || raw.transfer_minutes === null
    ? null
    : Number(raw.transfer_minutes);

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
  if (refuel_rate_lpm !== null && (!Number.isFinite(refuel_rate_lpm) || refuel_rate_lpm <= 0)) {
    throw new Error(`Invalid refuel_rate_lpm on node ${raw.id}`);
  }
  if (transfer_minutes !== null && (!Number.isFinite(transfer_minutes) || transfer_minutes < 0)) {
    throw new Error(`Invalid transfer_minutes on node ${raw.id}`);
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
  if (raw.name) out.name = String(raw.name);
  if (hasLatLon) {
    out.lat = lat;
    out.lon = lon;
  }
  if (Array.isArray(raw.allowed_modes) && raw.allowed_modes.length > 0) {
    out.allowed_modes = raw.allowed_modes.map(String).filter((m) => VEHICLE_MODES.includes(m));
  }
  if (raw.required_mode && VEHICLE_MODES.includes(raw.required_mode)) {
    out.required_mode = raw.required_mode;
  }
  if (raw.airport === true) out.airport = true;
  if (refuel_rate_lpm !== null) out.refuel_rate_lpm = refuel_rate_lpm;
  if (turnaround_minutes !== null && turnaround_minutes >= 0) out.turnaround_minutes = turnaround_minutes;
  if (swap_minutes !== null && swap_minutes >= 0) out.swap_minutes = swap_minutes;
  if (transfer_minutes !== null) out.transfer_minutes = transfer_minutes;
  return out;
}

export function normalizeVehicle(raw) {
  if (!raw || typeof raw !== 'object' || !raw.id) {
    throw new Error('Vehicle id must not be empty');
  }
  const mode = raw.mode ?? 'ev_truck';
  if (!VEHICLE_MODES.includes(mode)) {
    throw new Error(`Unsupported vehicle mode: ${mode}`);
  }
  const capacity = Number(raw.capacity);
  if (!Number.isFinite(capacity) || capacity <= 0) {
    throw new Error('Vehicle capacity must be positive');
  }
  const max_route_minutes = raw.max_route_minutes === undefined || raw.max_route_minutes === null
    ? Infinity
    : Number(raw.max_route_minutes);
  const fixed_cost_km = Number(raw.fixed_cost_km ?? 0.0);
  const curb_weight_kg = Number(raw.curb_weight_kg ?? (mode === 'cargo_plane' ? 120000 : mode === 'drone' ? 18 : 2000.0));
  const load_weight_kg_per_unit = Number(raw.load_weight_kg_per_unit ?? (mode === 'drone' ? 1.0 : 25.0));
  const energy_load_factor = Number(raw.energy_load_factor ?? 0.0);
  const charging_curve = raw.charging_curve ?? null;
  const home_node_id = raw.home_node_id ? String(raw.home_node_id) : null;
  const carrier_vehicle_id = raw.carrier_vehicle_id ? String(raw.carrier_vehicle_id) : null;

  if (max_route_minutes <= 0 || fixed_cost_km < 0) {
    throw new Error('Invalid route limit or fixed cost');
  }
  if (energy_load_factor < 0 || curb_weight_kg <= 0 || load_weight_kg_per_unit < 0) {
    throw new Error('Invalid vehicle weight or load-factor parameters');
  }

  let battery_kwh;
  let initial_charge_kwh;
  let reserve_kwh;
  let consumption_kwh_per_km;
  let speed_kmph;

  let fuel_liters = null;
  let initial_fuel_liters = null;
  let reserve_fuel_liters = null;
  let fuel_l_per_100km = null;
  let refuel_rate_lpm = null;
  let co2_kg_per_liter = null;
  let fuel_type = null;

  let cruise_speed_kmph = null;
  let jet_fuel_l_per_km = null;
  let climb_burn_liters = null;
  let descent_burn_liters = null;
  let cruise_altitude_m = null;
  let turnaround_minutes = null;
  let jet_stream_kmh = null;
  let max_range_km = null;

  let max_wind_severity = null;
  let swap_minutes = null;

  if (mode === 'ice_truck') {
    fuel_type = String(raw.fuel_type ?? 'diesel');
    fuel_liters = Number(raw.fuel_liters ?? raw.battery_kwh ?? 450.0);
    reserve_fuel_liters = Number(raw.reserve_fuel_liters ?? raw.reserve_kwh ?? fuel_liters * 0.1);
    initial_fuel_liters = Number(raw.initial_fuel_liters ?? raw.initial_charge_kwh ?? fuel_liters);
    fuel_l_per_100km = Number(raw.fuel_l_per_100km ?? (raw.consumption_kwh_per_km ? Number(raw.consumption_kwh_per_km) * 100 : 28.0));
    refuel_rate_lpm = Number(raw.refuel_rate_lpm ?? 80.0);
    co2_kg_per_liter = Number(raw.co2_kg_per_liter ?? (fuel_type === 'gasoline' ? 2.31 : 2.68));
    speed_kmph = Number(raw.speed_kmph ?? 78.0);
    if (fuel_liters <= 0 || fuel_l_per_100km <= 0 || refuel_rate_lpm <= 0 || speed_kmph <= 0) {
      throw new Error('ICE truck fuel capacity, burn rate, refuel rate, and speed must be positive');
    }
    battery_kwh = fuel_liters;
    initial_charge_kwh = initial_fuel_liters;
    reserve_kwh = reserve_fuel_liters;
    consumption_kwh_per_km = fuel_l_per_100km / 100.0;
  } else if (mode === 'cargo_plane') {
    fuel_type = 'jet_a1';
    fuel_liters = Number(raw.fuel_liters ?? raw.battery_kwh ?? 32000.0);
    reserve_fuel_liters = Number(raw.reserve_fuel_liters ?? raw.reserve_kwh ?? fuel_liters * 0.12);
    initial_fuel_liters = Number(raw.initial_fuel_liters ?? raw.initial_charge_kwh ?? fuel_liters);
    cruise_speed_kmph = Number(raw.cruise_speed_kmph ?? raw.speed_kmph ?? 820.0);
    speed_kmph = cruise_speed_kmph;
    jet_fuel_l_per_km = Number(raw.jet_fuel_l_per_km ?? (raw.consumption_kwh_per_km ?? 3.1));
    climb_burn_liters = Number(raw.climb_burn_liters ?? 180.0);
    descent_burn_liters = Number(raw.descent_burn_liters ?? 90.0);
    cruise_altitude_m = Number(raw.cruise_altitude_m ?? 10670.0);
    turnaround_minutes = Number(raw.turnaround_minutes ?? 60.0);
    refuel_rate_lpm = Number(raw.refuel_rate_lpm ?? 1800.0);
    co2_kg_per_liter = Number(raw.co2_kg_per_liter ?? 2.52);
    jet_stream_kmh = Number(raw.jet_stream_kmh ?? 65.0);
    max_range_km = Number(raw.max_range_km ?? 9000.0);
    if (fuel_liters <= 0 || jet_fuel_l_per_km <= 0 || cruise_speed_kmph <= 0 || max_range_km <= 0) {
      throw new Error('Cargo plane fuel, burn rate, cruise speed, and max_range_km must be positive');
    }
    battery_kwh = fuel_liters;
    initial_charge_kwh = initial_fuel_liters;
    reserve_kwh = reserve_fuel_liters;
    consumption_kwh_per_km = jet_fuel_l_per_km;
  } else if (mode === 'drone') {
    battery_kwh = Number(raw.battery_kwh ?? 4.2);
    reserve_kwh = Number(raw.reserve_kwh ?? battery_kwh * 0.12);
    initial_charge_kwh = Number(raw.initial_charge_kwh ?? battery_kwh);
    consumption_kwh_per_km = Number(raw.consumption_kwh_per_km ?? 0.085);
    speed_kmph = Number(raw.speed_kmph ?? 65.0);
    max_range_km = Number(raw.max_range_km ?? 35.0);
    max_wind_severity = Number(raw.max_wind_severity ?? 0.55);
    swap_minutes = Number(raw.swap_minutes ?? 3.0);
    cruise_altitude_m = Number(raw.cruise_altitude_m ?? 180.0);
    if (battery_kwh <= 0 || consumption_kwh_per_km <= 0 || speed_kmph <= 0 || max_range_km <= 0) {
      throw new Error('Drone battery, consumption, speed, and max_range_km must be positive');
    }
  } else {
    battery_kwh = Number(raw.battery_kwh);
    initial_charge_kwh = Number(raw.initial_charge_kwh);
    reserve_kwh = Number(raw.reserve_kwh);
    consumption_kwh_per_km = Number(raw.consumption_kwh_per_km);
    speed_kmph = Number(raw.speed_kmph ?? 40.0);
    if (battery_kwh <= 0 || consumption_kwh_per_km <= 0 || speed_kmph <= 0) {
      throw new Error('Vehicle capacity and battery capacity must be positive');
    }
  }

  if (!(reserve_kwh >= 0 && reserve_kwh < battery_kwh)) {
    throw new Error('Reserve must be non-negative and smaller than energy/fuel capacity');
  }
  if (!(initial_charge_kwh >= reserve_kwh && initial_charge_kwh <= battery_kwh)) {
    throw new Error('Initial charge/fuel must be between reserve and capacity');
  }
  if (charging_curve !== null && mode === 'ev_truck') {
    validateChargingCurve(charging_curve);
  }

  return {
    id: String(raw.id),
    mode,
    home_node_id,
    carrier_vehicle_id,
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
    charging_curve: mode === 'ev_truck' ? charging_curve : null,
    fuel_liters,
    initial_fuel_liters,
    reserve_fuel_liters,
    fuel_l_per_100km,
    refuel_rate_lpm,
    co2_kg_per_liter,
    fuel_type,
    cruise_speed_kmph,
    jet_fuel_l_per_km,
    climb_burn_liters,
    descent_burn_liters,
    cruise_altitude_m,
    turnaround_minutes,
    jet_stream_kmh,
    max_range_km,
    max_wind_severity,
    swap_minutes,
  };
}

export function normalizeHazards(raw = {}, originGeo = null) {
  const mapCircle = (z, idx, defaultPrefix, defaultLabel) => {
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
      id: String(z.id ?? `${defaultPrefix}${idx + 1}`),
      x,
      y,
      radius: Math.max(0.5, Number(z.radius_km ?? z.radius ?? 3.0)),
      label: String(z.label ?? defaultLabel),
    };
    if (defaultPrefix === 'Z') {
      out.speed_mult = Math.max(0.2, Math.min(1.0, Number(z.speed_mult ?? 0.65)));
      out.energy_mult = Math.max(1.0, Math.min(2.5, Number(z.energy_mult ?? 1.28)));
    }
    if (hasLatLon && Number.isFinite(lat) && Number.isFinite(lon)) {
      out.lat = lat;
      out.lon = lon;
    }
    return out;
  };

  const zones = Array.isArray(raw?.zones)
    ? raw.zones.map((z, idx) => mapCircle(z, idx, 'Z', 'Storm / Congestion'))
      .filter((z) => Number.isFinite(z.x) && Number.isFinite(z.y))
    : [];

  const no_fly_zones = Array.isArray(raw?.no_fly_zones)
    ? raw.no_fly_zones.map((z, idx) => {
      const c = mapCircle(z, idx, 'NFZ', 'Restricted Airspace');
      if (Number.isFinite(Number(z.min_altitude_m))) c.min_altitude_m = Number(z.min_altitude_m);
      if (Number.isFinite(Number(z.max_altitude_m))) c.max_altitude_m = Number(z.max_altitude_m);
      return c;
    }).filter((z) => Number.isFinite(z.x) && Number.isFinite(z.y))
    : [];

  const barriers = Array.isArray(raw?.barriers)
    ? raw.barriers.map((b, idx) => {
      const hasLatLon =
        b.lat1 !== undefined && b.lat1 !== null &&
        b.lon1 !== undefined && b.lon1 !== null &&
        b.lat2 !== undefined && b.lat2 !== null &&
        b.lon2 !== undefined && b.lon2 !== null;
      const out = {
        id: String(b.id ?? `B${idx + 1}`),
        x1: Number(b.x1),
        y1: Number(b.y1),
        x2: Number(b.x2),
        y2: Number(b.y2),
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

  const out = { zones, barriers, disabled_stations };
  if (no_fly_zones.length > 0) out.no_fly_zones = no_fly_zones;
  return out;
}

/**
 * Normalize cooperative intermodal handoffs / tandem drone-truck rendezvous links.
 * Supports:
 * - { type: 'transfer', id, inbound_vehicle_id, inbound_node_id, outbound_vehicle_id, outbound_node_id, transfer_minutes }
 * - { type: 'tandem_drone', id, carrier_vehicle_id, drone_vehicle_id, launch_node_id, recover_node_id, launch_buffer_minutes }
 */
export function normalizeIntermodalLinks(rawLinks = []) {
  if (!Array.isArray(rawLinks) || rawLinks.length === 0) return [];
  const out = [];
  for (let i = 0; i < rawLinks.length; i++) {
    const lk = rawLinks[i];
    if (!lk || typeof lk !== 'object') continue;
    const type = lk.type === 'tandem_drone' ? 'tandem_drone' : 'transfer';
    if (type === 'tandem_drone') {
      const carrier_vehicle_id = String(lk.carrier_vehicle_id ?? '');
      const drone_vehicle_id = String(lk.drone_vehicle_id ?? '');
      const launch_node_id = String(lk.launch_node_id ?? '');
      const recover_node_id = String(lk.recover_node_id ?? launch_node_id);
      if (!carrier_vehicle_id || !drone_vehicle_id || !launch_node_id) {
        throw new Error(`Invalid tandem_drone link at index ${i}`);
      }
      const launch_buffer_minutes = Math.max(0, Number(lk.launch_buffer_minutes ?? 2.0));
      out.push({
        id: String(lk.id ?? `TANDEM_${i + 1}`),
        type,
        carrier_vehicle_id,
        drone_vehicle_id,
        launch_node_id,
        recover_node_id,
        launch_buffer_minutes,
        label: String(lk.label ?? `${carrier_vehicle_id} ⇄ ${drone_vehicle_id}`),
      });
    } else {
      const inbound_vehicle_id = String(lk.inbound_vehicle_id ?? '');
      const outbound_vehicle_id = String(lk.outbound_vehicle_id ?? '');
      const transfer_node_id = String(lk.transfer_node_id ?? lk.inbound_node_id ?? '');
      if (!inbound_vehicle_id || !outbound_vehicle_id || !transfer_node_id) {
        throw new Error(`Invalid transfer link at index ${i}`);
      }
      const transfer_minutes = Math.max(0, Number(lk.transfer_minutes ?? 20.0));
      out.push({
        id: String(lk.id ?? `XFER_${i + 1}`),
        type,
        inbound_vehicle_id,
        outbound_vehicle_id,
        transfer_node_id,
        inbound_node_id: String(lk.inbound_node_id ?? transfer_node_id),
        outbound_node_id: String(lk.outbound_node_id ?? transfer_node_id),
        transfer_minutes,
        label: String(lk.label ?? `${inbound_vehicle_id} → ${outbound_vehicle_id}`),
      });
    }
  }
  return out;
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
  const intermodal_links = normalizeIntermodalLinks(data.intermodal_links ?? []);

  if (depot.kind !== 'depot') throw new Error("depot must have kind='depot'");
  if (!vehicles.length) throw new Error('At least one vehicle is required');
  if (!Number.isFinite(road_factor) || road_factor < 1) throw new Error('road_factor must be >= 1.0');
  if (customers.some((n) => n.kind !== 'customer')) throw new Error("All customers must have kind='customer'");
  if (stations.some((n) => !INFRA_NODE_KINDS.includes(n.kind))) {
    throw new Error(`All infrastructure stations must have kind in ${INFRA_NODE_KINDS.join(', ')}`);
  }

  const ids = [depot.id, ...customers.map((n) => n.id), ...stations.map((n) => n.id)];
  if (new Set(ids).size !== ids.length) throw new Error('Node IDs must be globally unique');
  const vIds = vehicles.map((v) => v.id);
  if (new Set(vIds).size !== vIds.length) throw new Error('Vehicle IDs must be unique');
  for (const c of customers) {
    if (c.demand <= 0) throw new Error(`Customer ${c.id} must have positive demand`);
  }

  const out = { depot, customers, stations, vehicles, road_factor, hazards, coord_mode };
  if (physics_params) out.physics_params = physics_params;
  if (intermodal_links.length > 0) out.intermodal_links = intermodal_links;
  if (data.routing_provider === 'osrm' || data.routing_provider === 'haversine') {
    out.routing_provider = data.routing_provider;
  }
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
  // ICE trucks and cargo aircraft experience ZERO cold-battery derating.
  if (isFuelMode(vehicle?.mode)) return vehicle.battery_kwh;
  if (!physicsParams) return vehicle.battery_kwh;
  const frac = usableBatteryFraction(physicsParams.ambient_temp_c, physicsParams);
  return Math.max(vehicle.reserve_kwh + 1.0, vehicle.battery_kwh * frac);
}
