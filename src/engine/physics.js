/**
 * NeuSolver v1.1.0 (NOVA Route) — Multi-modal longitudinal dynamics,
 * hazard evaluation, and station refill duration helpers.
 */

import {
  computeLongitudinalArcPhysics,
  haversineKm,
} from '../../physics.js';
import {
  bearingDeg,
  ccCvChargingMinutes,
  distPointToSeg,
  headingDirection,
  interpolatePosition,
  isAerialMode,
  nodeDistKm,
  projectWindAlongBearing,
  round,
  segmentsIntersect,
} from './models.js';
import { flightLevelForBearing } from './airspace.js';

export function computeArcHazard(a, b, hazards = null, ignoreBarriers = false) {
  const hz = hazards ?? { zones: [], barriers: [] };
  let blocked = false;
  if (!ignoreBarriers) {
    for (const br of hz.barriers ?? []) {
      if (segmentsIntersect(a.x, a.y, b.x, b.y, br.x1, br.y1, br.x2, br.y2)) {
        blocked = true;
        break;
      }
    }
  }
  let speedMult = 1.0;
  let energyMult = 1.0;
  let stormSeverity = 0.0;
  const useGeo = (
    a && b &&
    Number.isFinite(a.lat) && Number.isFinite(a.lon) &&
    Number.isFinite(b.lat) && Number.isFinite(b.lon)
  );
  for (const z of hz.zones ?? []) {
    let dist;
    if (useGeo && Number.isFinite(z.lat) && Number.isFinite(z.lon)) {
      const samples = 10;
      dist = Infinity;
      for (let s = 0; s <= samples; s++) {
        const pt = interpolatePosition(a, b, s / samples);
        const d = haversineKm(pt.lat, pt.lon, z.lat, z.lon);
        if (d < dist) dist = d;
      }
    } else {
      dist = distPointToSeg(z.x, z.y, a.x, a.y, b.x, b.y);
    }
    if (dist <= z.radius) {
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
  routingContext = null,
) {
  const mode = vehicle?.mode ?? 'ev_truck';
  const aerial = isAerialMode(mode);
  const legRoadFactor = aerial ? 1.0 : roadFactor;
  const osrmArc = (!aerial && routingContext && typeof routingContext.getArc === 'function')
    ? routingContext.getArc(a?.id, b?.id)
    : null;
  const km = (osrmArc && Number.isFinite(osrmArc.km) && osrmArc.km >= 0)
    ? osrmArc.km
    : nodeDistKm(a, b) * legRoadFactor;
  const bearing = bearingDeg(a, b);
  const dir = headingDirection(bearing);

  if (km <= 0) {
    return {
      km: 0,
      blocked: false,
      grounded: false,
      speedMult: 1,
      energyMult: 1,
      stormSeverity: 0,
      kwh: 0,
      fuelLiters: 0,
      co2Kg: 0,
      regenKwh: 0,
      hvacKwh: 0,
      travelMin: 0,
      grade: 0,
      bearingDeg: bearing,
      headingDir: dir,
      effectiveSpeedKmph: vehicle.speed_kmph,
      routingSource: osrmArc ? 'osrm' : 'haversine',
    };
  }

  // Aerial modes fly over ground road barriers
  const { blocked: hzBlocked, speedMult, energyMult, stormSeverity } = computeArcHazard(a, b, hazards, aerial);

  if (mode === 'ice_truck') {
    const baseFuelL = km * (vehicle.fuel_l_per_100km / 100.0);
    const loadRatio = Math.max(0.0, Math.min(1.5, remainingLoad / Math.max(vehicle.capacity, 1e-6)));
    const loadMult = 1.0 + Math.max(vehicle.energy_load_factor || 0.22, 0.12) * loadRatio;
    const deltaHM = useTerrain ? ((b.elevation_m ?? 0) - (a.elevation_m ?? 0)) : 0;
    const grade = deltaHM / Math.max(km * 1000.0, 1.0);
    const gradeMult = grade >= 0
      ? 1.0 + Math.min(0.65, grade * 12.0)
      : Math.max(0.72, 1.0 + grade * 4.0);
    const fuelLiters = Math.max(0.05 * baseFuelL, baseFuelL * loadMult * gradeMult * energyMult);
    const co2Kg = fuelLiters * (vehicle.co2_kg_per_liter ?? 2.68);
    const effectiveSpeed = Math.max(15.0, vehicle.speed_kmph * speedMult);
    const baseTravelMin = (osrmArc && Number.isFinite(osrmArc.min) && osrmArc.min > 0)
      ? osrmArc.min / Math.max(0.2, speedMult)
      : (km / effectiveSpeed) * 60.0;
    return {
      km,
      blocked: hzBlocked,
      grounded: false,
      speedMult,
      energyMult,
      stormSeverity,
      kwh: fuelLiters,
      fuelLiters,
      co2Kg,
      regenKwh: 0,
      hvacKwh: 0,
      travelMin: baseTravelMin,
      grade,
      bearingDeg: bearing,
      headingDir: dir,
      effectiveSpeedKmph: baseTravelMin > 1e-6 ? (km / (baseTravelMin / 60.0)) : effectiveSpeed,
      routingSource: osrmArc ? 'osrm' : 'haversine',
    };
  }

  if (mode === 'cargo_plane') {
    const altM = vehicle.cruise_altitude_m ?? flightLevelForBearing(bearing, 'cargo_plane', 0);
    const maxRange = vehicle.max_range_km ?? 9000.0;
    const rangeExceeded = km > maxRange + 1e-6;
    const altSpeedBoost = 1.0 + Math.min(0.12, Math.max(0, (altM - 9000) / 30000));
    const tasKmph = (vehicle.cruise_speed_kmph ?? vehicle.speed_kmph ?? 820) * altSpeedBoost;
    const jetTailwind = projectWindAlongBearing(vehicle.jet_stream_kmh ?? 65.0, bearing);
    const effectiveSpeed = Math.max(320.0, (tasKmph + jetTailwind) * Math.max(0.85, speedMult));
    const climbMin = 12.0;
    const descentMin = 10.0;
    const cruiseKm = Math.max(0, km - 240.0);
    const cruiseMin = (cruiseKm / effectiveSpeed) * 60.0;
    const travelMin = km < 260 ? (km / (effectiveSpeed * 0.72)) * 60.0 : climbMin + cruiseMin + descentMin;
    const burnRate = vehicle.jet_fuel_l_per_km ?? 3.1;
    const loadRatio = Math.max(0, Math.min(1.0, remainingLoad / Math.max(vehicle.capacity, 1e-6)));
    const payloadMult = 0.88 + 0.24 * loadRatio;
    const altEff = 1.0 - Math.min(0.06, Math.max(0, (altM - 9000) / 50000));
    const windBurnFactor = tasKmph / Math.max(320.0, tasKmph + jetTailwind);
    const climbBurn = vehicle.climb_burn_liters ?? 180.0;
    const descentBurn = vehicle.descent_burn_liters ?? 90.0;
    const fuelLiters = (climbBurn + descentBurn + cruiseKm * burnRate * altEff) * payloadMult * Math.max(0.82, Math.min(1.3, windBurnFactor));
    const co2Kg = fuelLiters * (vehicle.co2_kg_per_liter ?? 2.52);
    return {
      km,
      blocked: rangeExceeded,
      grounded: false,
      rangeExceeded,
      speedMult,
      energyMult,
      stormSeverity,
      kwh: fuelLiters,
      fuelLiters,
      co2Kg,
      regenKwh: 0,
      hvacKwh: 0,
      travelMin,
      grade: 0,
      bearingDeg: bearing,
      headingDir: dir,
      altitudeM: flightLevelForBearing(bearing, 'cargo_plane', 0),
      effectiveSpeedKmph: effectiveSpeed,
      tailwindKmh: round(jetTailwind, 2),
      tasKmph: round(tasKmph, 2),
      routingSource: 'great_circle',
    };
  }

  if (mode === 'drone') {
    const maxWind = vehicle.max_wind_severity ?? 0.55;
    const grounded = stormSeverity > maxWind;
    const rangeExceeded = km > (vehicle.max_range_km ?? 35.0) + 1e-6;
    const coldMult = physicsParams
      ? 1.0 + Math.max(0, (20 - physicsParams.ambient_temp_c) * 0.008)
      : 1.0;
    const loadRatio = Math.max(0, Math.min(1.2, remainingLoad / Math.max(vehicle.capacity, 1e-6)));
    const baseKwh = km * vehicle.consumption_kwh_per_km;
    const kwh = baseKwh * (1.0 + 0.18 * loadRatio) * energyMult * coldMult;
    const effectiveSpeed = Math.max(20.0, vehicle.speed_kmph * Math.max(0.55, speedMult));
    const travelMin = (km / effectiveSpeed) * 60.0 + 2.0;
    return {
      km,
      blocked: grounded || rangeExceeded,
      grounded,
      rangeExceeded,
      speedMult,
      energyMult,
      stormSeverity,
      kwh,
      fuelLiters: 0,
      co2Kg: 0,
      regenKwh: 0,
      hvacKwh: 0,
      travelMin,
      grade: 0,
      bearingDeg: bearing,
      headingDir: dir,
      altitudeM: flightLevelForBearing(bearing, 'drone', 0),
      effectiveSpeedKmph: effectiveSpeed,
      routingSource: 'great_circle',
    };
  }

  // Default: EV truck longitudinal dynamics
  if (physicsParams) {
    const deliveredFrac = Math.max(0, Math.min(1, 1.0 - Math.max(0, remainingLoad) / Math.max(vehicle.capacity, 1e-6)));
    const arc = computeLongitudinalArcPhysics({
      distKm: km,
      baseSpeedKmph: vehicle.speed_kmph,
      elevFromM: useTerrain ? (a.elevation_m ?? 0) : 0,
      elevToM: useTerrain ? (b.elevation_m ?? 0) : 0,
      curvatureKmInv: 0.0,
      stormSeverity,
      blocked: hzBlocked,
      params: physicsParams,
      payloadDeliveredFrac: deliveredFrac,
      soc,
    });
    const travelMin = (osrmArc && Number.isFinite(osrmArc.min) && osrmArc.min > 0)
      ? osrmArc.min / Math.max(0.2, speedMult)
      : arc.time_min;
    return {
      km,
      blocked: arc.blocked,
      grounded: false,
      speedMult,
      energyMult,
      stormSeverity,
      kwh: arc.energy_kwh,
      fuelLiters: 0,
      co2Kg: 0,
      regenKwh: arc.regen_kwh,
      hvacKwh: arc.hvac_kwh,
      travelMin,
      grade: arc.slope_pct,
      bearingDeg: bearing,
      headingDir: dir,
      effectiveSpeedKmph: arc.effective_speed_kmph,
      routingSource: osrmArc ? 'osrm' : 'haversine',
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
  const travelMin = (osrmArc && Number.isFinite(osrmArc.min) && osrmArc.min > 0)
    ? osrmArc.min / Math.max(0.2, speedMult)
    : (km / effectiveSpeed) * 60.0;
  return {
    km,
    blocked: hzBlocked,
    grounded: false,
    speedMult,
    energyMult,
    stormSeverity,
    kwh,
    fuelLiters: 0,
    co2Kg: 0,
    regenKwh,
    hvacKwh: 0,
    travelMin,
    grade,
    bearingDeg: bearing,
    headingDir: dir,
    effectiveSpeedKmph: effectiveSpeed,
    routingSource: osrmArc ? 'osrm' : 'haversine',
  };
}

export function stationRefillDurationMinutes(vehicle, station, startLevel, targetLevel) {
  const mode = vehicle?.mode ?? 'ev_truck';
  const amount = Math.max(0, targetLevel - startLevel);
  if (station?.kind === 'transfer_hub') {
    if (mode === 'cargo_plane') {
      const rate = station.refuel_rate_lpm ?? vehicle.refuel_rate_lpm ?? 1800.0;
      const turnaround = station.turnaround_minutes ?? vehicle.turnaround_minutes ?? 60.0;
      return turnaround + (amount / rate);
    }
    if (mode === 'ice_truck') {
      const rate = station.refuel_rate_lpm ?? vehicle.refuel_rate_lpm ?? 80.0;
      return amount <= 1e-12 ? 0.0 : amount / rate;
    }
    if (mode === 'drone') {
      return station.swap_minutes ?? vehicle.swap_minutes ?? 3.0;
    }
    if (station.charging_power_kw && station.charging_power_kw > 0) {
      return ccCvChargingMinutes(startLevel, targetLevel, targetLevel, station.charging_power_kw, vehicle.charging_curve);
    }
    return 0.0;
  }
  if (mode === 'ice_truck') {
    const rate = station.refuel_rate_lpm ?? vehicle.refuel_rate_lpm ?? 80.0;
    return amount <= 1e-12 ? 0.0 : amount / rate;
  }
  if (mode === 'cargo_plane') {
    const rate = station.refuel_rate_lpm ?? vehicle.refuel_rate_lpm ?? 1800.0;
    const turnaround = station.turnaround_minutes ?? vehicle.turnaround_minutes ?? 60.0;
    return turnaround + (amount / rate);
  }
  if (mode === 'drone') {
    return station.swap_minutes ?? vehicle.swap_minutes ?? 3.0;
  }
  return ccCvChargingMinutes(startLevel, targetLevel, targetLevel, station.charging_power_kw, vehicle.charging_curve);
}

export function stationEventKind(vehicle, station) {
  if (station?.kind === 'transfer_hub') return 'transfer_hub';
  const mode = vehicle?.mode ?? 'ev_truck';
  if (mode === 'ice_truck') return 'refuel';
  if (mode === 'cargo_plane') return 'airport_stop';
  if (mode === 'drone' && station.kind === 'drone_hub') return 'battery_swap';
  return 'charge';
}
