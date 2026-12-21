/**
 * NeuSolver v0.9.0 (NOVA Route) — First-Principles Longitudinal Vehicle Dynamics
 * & Risk-Aware Neuro-Symbolic Guidance Engine.
 *
 * Modules:
 *  - ISA atmosphere, aerodynamic drag, rolling resistance, drivetrain efficiency,
 *    curvature cornering speed caps, headwind projection, SOC-limited regen braking,
 *    HVAC auxiliary load, and cold-weather battery derating.
 *  - Time-dependent piecewise-linear speed model with FIFO verification.
 *  - Haversine great-circle distance & local equirectangular projection helpers.
 *  - Monte-Carlo logit-noise ensemble uncertainty (zero probability inversion).
 *  - Single-source multi-objective Pareto label-setting router (time, energy, risk) + CVaR.
 *  - Ornstein-Uhlenbeck storm evolution with O(N·K) greedy Wasserstein-1 scenario reduction.
 */

export const G_M_S2 = 9.81;
export const RHO0_KG_M3 = 1.225;
export const T0_KELVIN = 288.15;
export const SCALE_HEIGHT_M = 8434.5;
export const KMH_TO_MPS = 1.0 / 3.6;
export const EARTH_RADIUS_KM = 6371.0088;

export const DEFAULT_PHYSICS_PARAMS = Object.freeze({
  cd: 0.55,
  frontal_area_m2: 8.0,
  mass_empty_kg: 9000.0,
  payload_kg: 3000.0,
  crr0: 0.006,
  crr1: 0.00012,
  eta_low: 0.72,
  eta_nom: 0.88,
  eta_high: 0.80,
  eta_regen_max: 0.60,
  regen_power_kw: 120.0,
  hvac_base_kw: 2.0,
  hvac_per_delta_c_kw: 0.35,
  cabin_temp_c: 21.0,
  cold_derate_c: 5.0,
  cold_derate_per_c: 0.01,
  grip_dry: 0.85,
  ambient_temp_c: 20.0,
  wind_headwind_kmh: 0.0,
});

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function createRng(seed = 17) {
  let state = (seed >>> 0) || 1;
  return {
    random() {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    },
    gauss(mean = 0, std = 1) {
      const u1 = Math.max(this.random(), 1e-12);
      const u2 = this.random();
      return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    },
  };
}

function sigmoid(x) {
  if (x >= 30) return 1.0;
  if (x <= -30) return 0.0;
  return 1.0 / (1.0 + Math.exp(-x));
}

/**
 * Convert a 2D numeric matrix into strictly JSON-safe arrays (Infinity/NaN -> null).
 */
export function finiteMatrixToJson(matrix, digits = 6) {
  const factor = 10 ** digits;
  return matrix.map((row) =>
    row.map((v) => {
      if (!Number.isFinite(v)) return null;
      return Math.round(v * factor) / factor;
    }),
  );
}

/**
 * Great-circle Haversine distance in kilometres between two (lat, lon) pairs in degrees.
 */
export function haversineKm(lat1, lon1, lat2, lon2) {
  const toRad = Math.PI / 180;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.min(1, Math.sqrt(a)));
}

/**
 * Project geographic (lat, lon) into local equirectangular tangent-plane kilometres
 * relative to an origin (lat0, lon0).
 */
export function projectLatLonToKm(lat, lon, lat0, lon0) {
  const toRad = Math.PI / 180;
  const cosLat0 = Math.cos(lat0 * toRad);
  return {
    x: (lon - lon0) * toRad * EARTH_RADIUS_KM * cosLat0,
    y: (lat - lat0) * toRad * EARTH_RADIUS_KM,
  };
}

export function unprojectKmToLatLon(xKm, yKm, lat0, lon0) {
  const toDeg = 180 / Math.PI;
  const cosLat0 = Math.max(Math.cos((lat0 * Math.PI) / 180), 1e-6);
  return {
    lat: lat0 + (yKm / EARTH_RADIUS_KM) * toDeg,
    lon: lon0 + (xKm / (EARTH_RADIUS_KM * cosLat0)) * toDeg,
  };
}

export function normalizePhysicsParams(raw = {}) {
  const p = { ...DEFAULT_PHYSICS_PARAMS, ...(raw ?? {}) };
  for (const key of ['cd', 'frontal_area_m2', 'mass_empty_kg', 'payload_kg', 'regen_power_kw']) {
    p[key] = Number(p[key]);
    if (!Number.isFinite(p[key]) || p[key] <= 0) {
      throw new Error(`${key} must be a finite positive number`);
    }
  }
  p.crr0 = Number(p.crr0);
  p.crr1 = Number(p.crr1);
  if (!Number.isFinite(p.crr0) || p.crr0 <= 0 || p.crr0 >= 0.05) {
    throw new Error(`crr0 unreasonable: ${p.crr0}`);
  }
  if (!Number.isFinite(p.crr1) || p.crr1 < 0) {
    throw new Error(`crr1 must be >= 0`);
  }
  p.eta_low = Number(p.eta_low);
  p.eta_nom = Number(p.eta_nom);
  p.eta_high = Number(p.eta_high);
  p.eta_regen_max = Number(p.eta_regen_max);
  if (!(p.eta_nom > 0 && p.eta_nom <= 1)) {
    throw new Error('eta_nom must be in (0, 1]');
  }
  if (!(p.eta_regen_max >= 0 && p.eta_regen_max <= 1)) {
    throw new Error('eta_regen_max must be in [0, 1]');
  }
  p.hvac_base_kw = Math.max(0, Number(p.hvac_base_kw));
  p.hvac_per_delta_c_kw = Math.max(0, Number(p.hvac_per_delta_c_kw));
  p.cabin_temp_c = Number(p.cabin_temp_c);
  p.cold_derate_c = Number(p.cold_derate_c);
  p.cold_derate_per_c = Math.max(0, Number(p.cold_derate_per_c));
  p.grip_dry = clamp(Number(p.grip_dry), 0.1, 1.2);
  p.ambient_temp_c = Number(p.ambient_temp_c);
  p.wind_headwind_kmh = Number(p.wind_headwind_kmh);
  if (!Number.isFinite(p.ambient_temp_c) || !Number.isFinite(p.wind_headwind_kmh)) {
    throw new Error('ambient_temp_c and wind_headwind_kmh must be finite');
  }
  return p;
}

export function airDensityKgM3(elevM = 0.0, tempC = 20.0) {
  const rhoH = RHO0_KG_M3 * Math.exp(-elevM / SCALE_HEIGHT_M);
  return (rhoH * T0_KELVIN) / Math.max(tempC + 273.15, 100.0);
}

export function rollingResistanceCoeff(vKmh, crr0, crr1) {
  return clamp(crr0 + crr1 * vKmh, 0.0, 0.05);
}

export function drivetrainEfficiency(vKmh, params) {
  if (vKmh <= 20.0) return params.eta_low;
  if (vKmh <= 70.0) {
    const t = (vKmh - 20.0) / 50.0;
    return params.eta_low + t * (params.eta_nom - params.eta_low);
  }
  if (vKmh <= 110.0) {
    const t = (vKmh - 70.0) / 40.0;
    return params.eta_nom + t * (params.eta_high - params.eta_nom);
  }
  return params.eta_high;
}

export function corneringSpeedCapKmph(curvatureKmInv, grip, stormSeverity = 0.0) {
  const kappa = Math.abs(Number(curvatureKmInv ?? 0));
  if (kappa < 1e-9) return Infinity;
  const mu = grip * (1.0 - 0.45 * clamp(stormSeverity, 0.0, 1.0));
  const kappaMInv = Math.max(kappa / 1000.0, 1e-9);
  const capMps = Math.sqrt((mu * G_M_S2) / kappaMInv);
  return capMps / KMH_TO_MPS;
}

export function usableBatteryFraction(ambientTempC, params = DEFAULT_PHYSICS_PARAMS) {
  const deficit = Math.max(0.0, params.cold_derate_c - ambientTempC);
  return clamp(1.0 - deficit * params.cold_derate_per_c, 0.5, 1.0);
}

/**
 * Compute scalar longitudinal physics for a single arc (i -> j).
 * Reused identically by both `computePhysicsEdgeMatrices` and `evrp.js` (`computeArcPhysics` / `auditSolution`)
 * so matrix API and route evaluator share a single source of truth.
 */
export function computeLongitudinalArcPhysics({
  distKm,
  baseSpeedKmph = 70.0,
  elevFromM = 0.0,
  elevToM = 0.0,
  curvatureKmInv = 0.0,
  stormSeverity = 0.0,
  blocked = false,
  params = DEFAULT_PHYSICS_PARAMS,
  payloadDeliveredFrac = 0.0,
  soc = 0.8,
}) {
  if (blocked) {
    return {
      blocked: true,
      time_min: Infinity,
      energy_kwh: Infinity,
      effective_speed_kmph: NaN,
      slope_pct: 0,
      traction_force_n: Infinity,
      regen_kwh: 0,
      regen_fraction: 0,
      hvac_kwh: Infinity,
    };
  }
  if (distKm <= 0) {
    return {
      blocked: false,
      time_min: 0,
      energy_kwh: 0,
      effective_speed_kmph: baseSpeedKmph,
      slope_pct: 0,
      traction_force_n: 0,
      regen_kwh: 0,
      regen_fraction: 0,
      hvac_kwh: 0,
    };
  }

  const sev = clamp(stormSeverity, 0.0, 1.0);
  const dhM = elevToM - elevFromM;
  const slope = clamp(dhM / Math.max(distKm * 1000.0, 50.0), -0.25, 0.25);
  const cap = corneringSpeedCapKmph(curvatureKmInv, params.grip_dry, sev);
  const vEff = Math.max(Math.min(baseSpeedKmph, cap) / (1.0 + 0.9 * sev), 5.0);

  const mass = params.mass_empty_kg + params.payload_kg * (1.0 - clamp(payloadDeliveredFrac, 0.0, 1.0));
  const vMps = vEff * KMH_TO_MPS;
  const gradeAngle = Math.atan(slope); // exact dh / horizontal distance = tan(theta)

  const crr = rollingResistanceCoeff(vEff, params.crr0, params.crr1) * (1.0 + 0.30 * sev);
  const fRr = crr * mass * G_M_S2 * Math.cos(gradeAngle);

  const rho = 0.5 * (
    airDensityKgM3(elevFromM, params.ambient_temp_c) +
    airDensityKgM3(elevToM, params.ambient_temp_c)
  );
  const vAir = Math.max(vMps + params.wind_headwind_kmh * KMH_TO_MPS, 0.0);
  const fAero = 0.5 * rho * params.cd * params.frontal_area_m2 * vAir * vAir;
  const fGrade = mass * G_M_S2 * Math.sin(gradeAngle);
  const fReq = fRr + fAero + fGrade;

  const etaDrive = drivetrainEfficiency(vEff, params);
  const distanceM = distKm * 1000.0;
  const energyTractionJ = fReq >= 0.0 ? (fReq * distanceM) / etaDrive : 0.0;

  const socDerate = clamp((0.95 - soc) / 0.15, 0.0, 1.0);
  const energyCapJ = (params.regen_power_kw * 1000.0 * distanceM) / Math.max(vMps, 1.0);
  const regenAvailableJ = fReq < 0.0 ? -fReq * distanceM * params.eta_regen_max : 0.0;
  const regenJ = Math.min(regenAvailableJ, energyCapJ) * socDerate;
  const regenFraction = fReq < -1e-9 ? regenJ / Math.max(-fReq * distanceM, 1e-9) : 0.0;

  const timeH = distKm / Math.max(vEff, 1e-6);
  const hvacKw = params.hvac_base_kw + params.hvac_per_delta_c_kw * Math.abs(params.cabin_temp_c - params.ambient_temp_c);
  const hvacKwh = hvacKw * timeH;
  const rawKwh = (energyTractionJ - regenJ) / 3.6e6 + hvacKwh;
  const energyKwh = Math.max(rawKwh, 0.02 * distKm);

  return {
    blocked: false,
    time_min: timeH * 60.0,
    energy_kwh: energyKwh,
    effective_speed_kmph: vEff,
    slope_pct: slope,
    traction_force_n: fReq,
    regen_kwh: regenJ / 3.6e6,
    regen_fraction: regenFraction,
    hvac_kwh: hvacKwh,
  };
}

/**
 * Build full (N x N) longitudinal physics matrices matching the v0.9.0 API spec.
 */
export function computePhysicsEdgeMatrices({
  distKm,
  baseSpeedKmph = 70.0,
  elevM = null,
  curvatureKmInv = null,
  ambientTempC = 20.0,
  windHeadwindKmh = 0.0,
  stormZones = [],
  blockedEdges = [],
  offlineStations = [],
  params = null,
  payloadDeliveredFrac = 0.0,
  soc = 0.8,
}) {
  if (!Array.isArray(distKm) || distKm.length === 0) {
    throw new Error('dist_km must be a non-empty square matrix');
  }
  const n = distKm.length;
  for (let i = 0; i < n; i++) {
    if (!Array.isArray(distKm[i]) || distKm[i].length !== n) {
      throw new Error('dist_km must be a square matrix');
    }
    for (let j = 0; j < n; j++) {
      const v = Number(distKm[i][j]);
      if (!Number.isFinite(v) || v < 0) {
        throw new Error('dist_km must contain finite non-negative distances');
      }
    }
  }
  const baseSpeed = Number(baseSpeedKmph);
  if (!Number.isFinite(baseSpeed) || baseSpeed <= 0) {
    throw new Error('base_speed_kmph must be positive');
  }
  const payloadFrac = Number(payloadDeliveredFrac);
  const socVal = Number(soc);
  if (!Number.isFinite(payloadFrac) || payloadFrac < 0 || payloadFrac > 1) {
    throw new Error('payload_delivered_frac must be in [0, 1]');
  }
  if (!Number.isFinite(socVal) || socVal < 0 || socVal > 1) {
    throw new Error('soc must be in [0, 1]');
  }
  if (elevM !== null && (!Array.isArray(elevM) || elevM.length !== n || !elevM.every((v) => Number.isFinite(Number(v))))) {
    throw new Error(`elev_m must have length ${n} with finite numbers`);
  }
  if (curvatureKmInv !== null) {
    if (!Array.isArray(curvatureKmInv) || curvatureKmInv.length !== n || curvatureKmInv.some((r) => !Array.isArray(r) || r.length !== n)) {
      throw new Error(`curvature_km_inv must have shape (${n}, ${n})`);
    }
  }

  const p = normalizePhysicsParams({
    ...(params ?? {}),
    ambient_temp_c: ambientTempC,
    wind_headwind_kmh: windHeadwindKmh,
  });

  const blocked = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (__, j) => i === j),
  );
  const stormSev = Array.from({ length: n }, () => new Array(n).fill(0.0));

  for (const entry of stormZones ?? []) {
    if (!Array.isArray(entry) || entry.length < 3) continue;
    const [i, j, sev] = entry;
    if (i >= 0 && i < n && j >= 0 && j < n && i !== j) {
      stormSev[i][j] = Math.max(stormSev[i][j], clamp(Number(sev), 0.0, 1.0));
    }
  }
  for (const edge of blockedEdges ?? []) {
    if (!Array.isArray(edge) || edge.length < 2) continue;
    const [i, j] = edge;
    if (i >= 0 && i < n && j >= 0 && j < n) blocked[i][j] = true;
  }
  for (const st of offlineStations ?? []) {
    const s = Number(st);
    if (Number.isInteger(s) && s >= 0 && s < n) {
      for (let k = 0; k < n; k++) {
        blocked[k][s] = true;
        blocked[s][k] = true;
      }
    }
  }

  const timeMin = Array.from({ length: n }, () => new Array(n).fill(0));
  const energyKwh = Array.from({ length: n }, () => new Array(n).fill(0));
  const effSpeed = Array.from({ length: n }, () => new Array(n).fill(NaN));
  const slopePct = Array.from({ length: n }, () => new Array(n).fill(0));
  const tractionN = Array.from({ length: n }, () => new Array(n).fill(Infinity));
  const regenFrac = Array.from({ length: n }, () => new Array(n).fill(0));
  const hvacKwh = Array.from({ length: n }, () => new Array(n).fill(Infinity));

  for (let i = 0; i < n; i++) {
    const eFrom = elevM ? Number(elevM[i]) : 0.0;
    for (let j = 0; j < n; j++) {
      const eTo = elevM ? Number(elevM[j]) : 0.0;
      const kappa = curvatureKmInv ? Number(curvatureKmInv[i][j]) : 0.0;
      const res = computeLongitudinalArcPhysics({
        distKm: Number(distKm[i][j]),
        baseSpeedKmph: baseSpeed,
        elevFromM: eFrom,
        elevToM: eTo,
        curvatureKmInv: kappa,
        stormSeverity: stormSev[i][j],
        blocked: blocked[i][j],
        params: p,
        payloadDeliveredFrac: payloadFrac,
        soc: socVal,
      });
      timeMin[i][j] = res.time_min;
      energyKwh[i][j] = res.energy_kwh;
      effSpeed[i][j] = res.effective_speed_kmph;
      slopePct[i][j] = res.slope_pct;
      tractionN[i][j] = res.traction_force_n;
      regenFrac[i][j] = res.regen_fraction;
      hvacKwh[i][j] = res.hvac_kwh;
    }
  }

  return {
    time_min: timeMin,
    energy_kwh: energyKwh,
    effective_speed_kmph: effSpeed,
    slope_pct: slopePct,
    storm_severity: stormSev,
    blocked_mask: blocked,
    traction_force_n: tractionN,
    regen_fraction: regenFrac,
    hvac_kwh: hvacKwh,
    usable_battery_frac: usableBatteryFraction(p.ambient_temp_c, p),
  };
}

/**
 * Piecewise-linear time-of-day speed model with damped midpoint solver and FIFO check.
 */
export class TimeDependentTravelTimeModel {
  constructor(profile) {
    if (!Array.isArray(profile) || profile.length < 2) {
      throw new Error('need at least 2 (minute, km/h) anchors');
    }
    const pts = profile.map(([t, v]) => [Number(t), Number(v)]).sort((a, b) => a[0] - b[0]);
    for (let i = 0; i < pts.length; i++) {
      if (!Number.isFinite(pts[i][0]) || !Number.isFinite(pts[i][1]) || pts[i][1] <= 0) {
        throw new Error('profile speeds must be finite and positive');
      }
      if (i > 0 && pts[i][0] === pts[i - 1][0]) {
        throw new Error('profile times must be unique');
      }
    }
    this._times = pts.map((p) => p[0]);
    this._speeds = pts.map((p) => p[1]);
  }

  speedAt(minute) {
    const t = this._times;
    const v = this._speeds;
    if (minute <= t[0]) return v[0];
    const last = t.length - 1;
    if (minute >= t[last]) return v[last];
    for (let i = 0; i < last; i++) {
      if (minute >= t[i] && minute <= t[i + 1]) {
        const f = (minute - t[i]) / (t[i + 1] - t[i]);
        return v[i] + f * (v[i + 1] - v[i]);
      }
    }
    return v[last];
  }

  travelTimeMin(distKm, depMin) {
    if (distKm < 0) throw new Error('dist_km must be non-negative');
    let arrival = depMin + (distKm / Math.max(this.speedAt(depMin), 1e-6)) * 60.0;
    for (let iter = 0; iter < 30; iter++) {
      const mid = 0.5 * (depMin + arrival);
      const updated = depMin + (distKm / Math.max(this.speedAt(mid), 1e-6)) * 60.0;
      if (Math.abs(updated - arrival) < 1e-6) {
        arrival = updated;
        break;
      }
      arrival = 0.5 * (arrival + updated); // damped fixed-point avoids sharp-drop oscillation
    }
    return arrival;
  }

  verifyFifo(distKm = 25.0, gridMin = 360) {
    if (gridMin < 2) throw new Error('grid_min must be >= 2');
    let prev = this.travelTimeMin(distKm, 0.0);
    for (let i = 1; i < gridMin; i++) {
      const dep = (1440.0 * i) / (gridMin - 1);
      const arr = this.travelTimeMin(distKm, dep);
      if (arr < prev - 1e-9) return false;
      prev = arr;
    }
    return true;
  }
}

/**
 * Monte-Carlo logit-noise ensemble uncertainty (avoids probability inversion
 * where multiplying negative logits by 0 turns sigmoid(-10) into 0.5).
 */
export function neuralEnsembleUncertainty(baseProbMatrix, blockedMask = null, { nMembers = 12, dropout = 0.15, seed = 17 } = {}) {
  if (nMembers < 1) throw new Error('nMembers must be >= 1');
  if (!(dropout >= 0 && dropout < 1)) throw new Error('dropout must be in [0, 1)');
  const n = baseProbMatrix.length;
  const rng = createRng(seed);
  const noiseScale = Math.sqrt(dropout / Math.max(1.0 - dropout, 1e-6)) * 0.55;

  const mean = Array.from({ length: n }, () => new Array(n).fill(0.0));
  const std = Array.from({ length: n }, () => new Array(n).fill(0.0));

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const p0 = Number(baseProbMatrix[i][j]);
      if ((blockedMask && blockedMask[i][j]) || p0 <= 1e-12) {
        mean[i][j] = 0.0;
        std[i][j] = 0.0;
        continue;
      }
      const pClip = clamp(p0, 1e-6, 1.0 - 1e-6);
      const logit = Math.log(pClip / (1.0 - pClip));
      let sum = 0.0;
      let sumSq = 0.0;
      for (let k = 0; k < nMembers; k++) {
        const sample = sigmoid(logit + rng.gauss(0.0, noiseScale));
        sum += sample;
        sumSq += sample * sample;
      }
      const mu = sum / nMembers;
      const variance = Math.max(0.0, sumSq / nMembers - mu * mu);
      mean[i][j] = clamp(mu, 0.0, 1.0);
      std[i][j] = clamp(Math.sqrt(variance), 0.0, 1.0);
    }
  }
  return { mean, std };
}

/**
 * Discrete CVaR_alpha of a flat or 2D risk distribution.
 */
export function cvarEdgeRisk(risks, alpha = 0.9) {
  if (!(alpha >= 0 && alpha < 1)) throw new Error('alpha must be in [0, 1)');
  const flat = [];
  for (const item of risks) {
    if (Array.isArray(item)) {
      for (const v of item) {
        if (Number.isFinite(v)) flat.push(v);
      }
    } else if (Number.isFinite(item)) {
      flat.push(item);
    }
  }
  if (!flat.length) return 0.0;
  flat.sort((a, b) => a - b);
  const k = Math.max(1, Math.ceil((1.0 - alpha) * flat.length));
  let tailSum = 0.0;
  for (let i = flat.length - k; i < flat.length; i++) tailSum += flat[i];
  return tailSum / k;
}

/**
 * Single-source multi-objective (time, energy, risk) Pareto Label-Setting Router
 * with exact dominance pruning and O(1) deque frontier.
 */
export class ParetoLabelSettingRouter {
  constructor(timeMin, energyKwh, risk, blocked, maxLabels = 8) {
    const n = timeMin.length;
    if (energyKwh.length !== n || risk.length !== n || blocked.length !== n) {
      throw new Error('All edge matrices must have identical shapes');
    }
    if (maxLabels < 1) throw new Error('maxLabels must be >= 1');
    this.n = n;
    this.time = timeMin;
    this.energy = energyKwh;
    this.risk = risk;
    this.blocked = blocked;
    this.maxLabels = maxLabels;

    let maxT = 1e-6;
    let maxE = 1e-6;
    this.adj = Array.from({ length: n }, () => []);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j || blocked[i][j]) continue;
        const t = timeMin[i][j];
        const e = energyKwh[i][j];
        const r = risk[i][j];
        if (!Number.isFinite(t) || !Number.isFinite(e) || !Number.isFinite(r)) continue;
        this.adj[i].push(j);
        if (t > maxT) maxT = t;
        if (e > maxE) maxE = e;
      }
    }
    this.tScale = maxT;
    this.eScale = maxE;
  }

  static dominates(a, b) {
    return (
      a.time_min <= b.time_min + 1e-12 &&
      a.energy_kwh <= b.energy_kwh + 1e-12 &&
      a.risk <= b.risk + 1e-12 &&
      (a.time_min < b.time_min - 1e-12 ||
        a.energy_kwh < b.energy_kwh - 1e-12 ||
        a.risk < b.risk - 1e-12)
    );
  }

  _score(lab) {
    return lab.time_min / this.tScale + lab.energy_kwh / this.eScale + lab.risk;
  }

  _mergeChanged(oldLabels, cand) {
    for (const k of oldLabels) {
      if (ParetoLabelSettingRouter.dominates(k, cand)) return { labels: oldLabels, changed: false };
    }
    const kept = oldLabels.filter((k) => !ParetoLabelSettingRouter.dominates(cand, k));
    kept.push(cand);
    if (kept.length > this.maxLabels) {
      kept.sort((a, b) => this._score(a) - this._score(b));
      const trimmed = kept.slice(0, this.maxLabels);
      if (!trimmed.includes(cand)) return { labels: oldLabels, changed: false };
      return { labels: trimmed, changed: true };
    }
    return { labels: kept, changed: true };
  }

  routeAll(origin, dest = null) {
    if (origin < 0 || origin >= this.n) throw new Error('origin index out of range');
    const labels = Array.from({ length: this.n }, () => []);
    labels[origin] = [{ nodes: [origin], time_min: 0.0, energy_kwh: 0.0, risk: 0.0 }];
    const queue = [origin];
    let head = 0;
    const queued = new Uint8Array(this.n);
    queued[origin] = 1;
    let expansions = 0;
    const maxExpansions = Math.max(4000, this.n * this.n * 6);

    while (head < queue.length && expansions < maxExpansions) {
      const i = queue[head++];
      queued[i] = 0;
      expansions++;
      const curLabels = labels[i];
      const nbrs = this.adj[i];
      if (!nbrs.length || !curLabels.length) continue;

      for (const lab of [...curLabels]) {
        const visited = new Set(lab.nodes);
        for (const j of nbrs) {
          if (visited.has(j)) continue;
          const cand = {
            nodes: [...lab.nodes, j],
            time_min: lab.time_min + this.time[i][j],
            energy_kwh: lab.energy_kwh + this.energy[i][j],
            risk: lab.risk + this.risk[i][j],
          };
          const { labels: merged, changed } = this._mergeChanged(labels[j], cand);
          if (changed) {
            labels[j] = merged;
            if (j !== dest && !queued[j]) {
              queue.push(j);
              queued[j] = 1;
            }
          }
        }
      }
    }

    const out = {};
    for (let j = 0; j < this.n; j++) {
      if (labels[j].length) {
        out[j] = [...labels[j]].sort((a, b) => this._score(a) - this._score(b));
      }
    }
    return out;
  }

  route(origin, dest) {
    if (dest < 0 || dest >= this.n) throw new Error('dest index out of range');
    return this.routeAll(origin, dest)[dest] ?? [];
  }
}

/**
 * Ornstein-Uhlenbeck storm evolution with O(N·K) greedy Wasserstein-1 scenario reduction.
 */
export class StormScenarioGenerator {
  constructor(zones, { theta = 0.15, sigma = 0.20, seed = 7 } = {}) {
    if (zones < 1) throw new Error('zones must be >= 1');
    this.zones = zones;
    this.theta = theta;
    this.sigma = sigma;
    this.rng = createRng(seed);
  }

  simulate(severity0, { horizonMin = 360.0, dtMin = 15.0, nScenarios = 48 } = {}) {
    if (dtMin <= 0 || horizonMin < 0 || nScenarios < 1) {
      throw new Error('Invalid simulation horizon, step, or scenario count');
    }
    if (!Array.isArray(severity0) || severity0.length !== this.zones) {
      throw new Error(`severity0 must have length ${this.zones}`);
    }
    const steps = Math.floor(horizonMin / dtMin) + 1;
    const h = dtMin / 60.0;
    const sqrtH = Math.sqrt(h);
    const out = new Array(nScenarios);

    for (let s = 0; s < nScenarios; s++) {
      const traj = new Array(steps);
      let x = severity0.map((v) => clamp(Number(v), 0.0, 1.0));
      traj[0] = [...x];
      for (let t = 1; t < steps; t++) {
        x = x.map((xi) => clamp(xi + this.theta * (0.5 - xi) * h + this.sigma * this.rng.gauss(0.0, sqrtH), 0.0, 1.0));
        traj[t] = x;
      }
      out[s] = traj;
    }
    return out;
  }

  static wassersteinReduce(scenarios, nKeep = 4) {
    if (!Array.isArray(scenarios) || scenarios.length === 0) {
      throw new Error('scenarios must contain at least one scenario');
    }
    const nScen = scenarios.length;
    const k = Math.max(1, Math.min(nKeep, nScen));
    const flat = scenarios.map((sc) => sc.flat());
    const dim = flat[0].length;

    // Coordinate-wise median center
    const center = new Float64Array(dim);
    const col = new Float64Array(nScen);
    for (let d = 0; d < dim; d++) {
      for (let s = 0; s < nScen; s++) col[s] = flat[s][d];
      col.sort();
      center[d] = col[Math.floor(nScen / 2)];
    }

    const l1 = (a, b) => {
      let sum = 0.0;
      for (let d = 0; d < dim; d++) sum += Math.abs(a[d] - b[d]);
      return sum;
    };

    let first = 0;
    let firstDist = Infinity;
    for (let s = 0; s < nScen; s++) {
      const d = l1(flat[s], center);
      if (d < firstDist) { firstDist = d; first = s; }
    }

    const kept = [first];
    const distMat = Array.from({ length: k }, () => new Float64Array(nScen));
    const minDist = new Float64Array(nScen);
    for (let s = 0; s < nScen; s++) {
      const d = l1(flat[s], flat[first]);
      distMat[0][s] = d;
      minDist[s] = d;
    }

    for (let slot = 1; slot < k; slot++) {
      let bestIdx = 0;
      let bestVal = -1;
      for (let s = 0; s < nScen; s++) {
        if (kept.includes(s)) continue;
        if (minDist[s] > bestVal) { bestVal = minDist[s]; bestIdx = s; }
      }
      kept.push(bestIdx);
      for (let s = 0; s < nScen; s++) {
        const d = l1(flat[s], flat[bestIdx]);
        distMat[slot][s] = d;
        if (d < minDist[s]) minDist[s] = d;
      }
    }

    const counts = new Float64Array(k);
    for (let s = 0; s < nScen; s++) {
      let bestSlot = 0;
      let bestD = distMat[0][s];
      for (let slot = 1; slot < k; slot++) {
        if (distMat[slot][s] < bestD) { bestD = distMat[slot][s]; bestSlot = slot; }
      }
      counts[bestSlot] += 1;
    }
    const weights = Array.from(counts, (c) => c / nScen);
    return {
      scenarios: kept.map((idx) => scenarios[idx]),
      weights,
    };
  }
}

/**
 * Full risk-aware neuro-symbolic guidance pipeline for a Node.js EVRPTW instance.
 */
export function buildNeuroSymbolicGuidance({
  nodes,
  distKm,
  baseProbMatrix,
  stormSeverityMatrix,
  blockedMask,
  physicsMatrices,
  riskAversion = 0.6,
  nEnsemble = 12,
  dropout = 0.15,
  maxLabels = 6,
  nScenarios = 48,
  nKeepScenarios = 4,
  seed = 17,
}) {
  const n = nodes.length;
  const rAv = clamp(Number(riskAversion), 0.0, 1.0);
  const { mean: pMean, std: pStd } = neuralEnsembleUncertainty(baseProbMatrix, blockedMask, {
    nMembers: nEnsemble,
    dropout,
    seed,
  });

  // Collect active storm edges for OU/W1 multi-scenario evolution
  const stormPairs = [];
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i !== j && stormSeverityMatrix[i][j] > 1e-6) {
        stormPairs.push([i, j, stormSeverityMatrix[i][j]]);
      }
    }
  }

  let scenarioWeights = [1.0];
  let expectedZoneSeverity = [];
  const stormEff = stormSeverityMatrix.map((row) => [...row]);

  if (stormPairs.length > 0) {
    // Cap tracked OU zones to 12 representative corridors for sub-5ms responsiveness
    const tracked = [...stormPairs].sort((a, b) => b[2] - a[2]).slice(0, 12);
    const sev0 = tracked.map((x) => x[2]);
    const gen = new StormScenarioGenerator(tracked.length, { seed });
    const sims = gen.simulate(sev0, { nScenarios });
    const reduced = StormScenarioGenerator.wassersteinReduce(sims, Math.min(nKeepScenarios, sims.length));
    scenarioWeights = reduced.weights;

    expectedZoneSeverity = tracked.map((_, zIdx) => {
      let expVal = 0.0;
      for (let k = 0; k < reduced.scenarios.length; k++) {
        const traj = reduced.scenarios[k];
        let trajMean = 0.0;
        for (let t = 0; t < traj.length; t++) trajMean += traj[t][zIdx];
        expVal += scenarioWeights[k] * (trajMean / traj.length);
      }
      return expVal;
    });
    for (let zIdx = 0; zIdx < tracked.length; zIdx++) {
      const [zi, zj] = tracked[zIdx];
      stormEff[zi][zj] = Math.max(stormEff[zi][zj], expectedZoneSeverity[zIdx]);
    }
  }

  const riskMatrix = Array.from({ length: n }, () => new Array(n).fill(0.0));
  const rawEdgeScores = Array.from({ length: n }, () => new Array(n).fill(0.0));
  const edgePrior = Array.from({ length: n }, () => new Array(n).fill(0.0));
  const flatRisks = [];
  let maxEpi = 0.0;
  let sumEpi = 0.0;
  let epiCount = 0;

  for (let i = 0; i < n; i++) {
    let rowSum = 0.0;
    for (let j = 0; j < n; j++) {
      if (blockedMask[i][j]) {
        riskMatrix[i][j] = 1.0;
        rawEdgeScores[i][j] = 0.0;
        continue;
      }
      const slopeRisk = clamp(Math.abs(physicsMatrices.slope_pct[i][j]) / 0.25, 0.0, 1.0);
      const epi = clamp(pStd[i][j] / 0.25, 0.0, 1.0);
      const r = clamp(0.45 * stormEff[i][j] + 0.30 * slopeRisk + 0.25 * epi, 0.0, 1.0);
      riskMatrix[i][j] = r;
      flatRisks.push(r);
      const sc = pMean[i][j] * Math.exp(-rAv * r);
      rawEdgeScores[i][j] = sc;
      rowSum += sc;
      if (pStd[i][j] > maxEpi) maxEpi = pStd[i][j];
      sumEpi += pStd[i][j];
      epiCount++;
    }
    if (rowSum > 1e-9) {
      for (let j = 0; j < n; j++) edgePrior[i][j] = rawEdgeScores[i][j] / rowSum;
    }
  }

  const router = new ParetoLabelSettingRouter(
    physicsMatrices.time_min,
    physicsMatrices.energy_kwh,
    riskMatrix,
    blockedMask,
    maxLabels,
  );
  const allPaths = router.routeAll(0);
  const paretoAdvice = {};
  for (let j = 1; j < n; j++) {
    if (nodes[j].kind === 'customer') {
      paretoAdvice[nodes[j].id] = (allPaths[j] ?? []).map((p) => ({
        node_ids: p.nodes.map((idx) => nodes[idx].id),
        time_min: Math.round(p.time_min * 100) / 100,
        energy_kwh: Math.round(p.energy_kwh * 1000) / 1000,
        risk: Math.round(p.risk * 1000) / 1000,
      }));
    }
  }

  return {
    edge_prior: finiteMatrixToJson(edgePrior, 5),
    raw_edge_scores: finiteMatrixToJson(rawEdgeScores, 5),
    risk_matrix: finiteMatrixToJson(riskMatrix, 4),
    epistemic_std: finiteMatrixToJson(pStd, 4),
    mean_epistemic_std: epiCount > 0 ? Math.round((sumEpi / epiCount) * 10000) / 10000 : 0,
    max_epistemic_std: Math.round(maxEpi * 10000) / 10000,
    cvar_90: Math.round(cvarEdgeRisk(flatRisks, 0.9) * 10000) / 10000,
    usable_battery_frac: Math.round(physicsMatrices.usable_battery_frac * 10000) / 10000,
    scenario_weights: scenarioWeights.map((w) => Math.round(w * 10000) / 10000),
    expected_storm_severity: expectedZoneSeverity.map((s) => Math.round(s * 10000) / 10000),
    tracked_storm_corridors: stormPairs.length,
    pareto_advice: paretoAdvice,
    dist_km: finiteMatrixToJson(distKm, 3),
  };
}
