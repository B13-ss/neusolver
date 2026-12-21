/**
 * NeuSolver v1.1.0 (NOVA Route) — 3D directional flight-level stratification,
 * no-fly zone checking, and 4D spatiotemporal conflict detection & resolution.
 */

import { haversineKm } from '../../physics.js';
import {
  bearingDeg,
  distPointToSeg,
  headingDirection,
  interpolatePosition,
  isAerialMode,
  nodeDistKm,
  round,
} from './models.js';

export const FLIGHT_LEVELS = {
  cargo_plane: {
    east: [9450, 10060, 10670, 11280, 11890], // FL310, FL330, FL350, FL370, FL390 (odd)
    west: [9140, 9750, 10360, 10970, 11580],  // FL300, FL320, FL340, FL360, FL380 (even)
    sep_horiz_km: 50.0,
    sep_vert_m: 300.0,
    hold_step_min: 5.0,
  },
  drone: {
    east: [150, 210, 270, 330, 390], // odd 30m-stratified layers (120m–400m)
    west: [120, 180, 240, 300, 360], // even 30m-stratified layers (120m–400m)
    sep_horiz_km: 1.5,
    sep_vert_m: 25.0,
    hold_step_min: 2.0,
  },
};

export function formatFlightLevel(altitudeM, mode) {
  if (!Number.isFinite(altitudeM)) return null;
  if (mode === 'cargo_plane') {
    const fl = Math.round((altitudeM * 3.28084) / 100);
    return `FL${fl}`;
  }
  return `${Math.round(altitudeM)}m`;
}

export function flightLevelForBearing(bearing, mode, slotIndex = 0) {
  const spec = FLIGHT_LEVELS[mode];
  if (!spec) return null;
  const dir = headingDirection(bearing);
  const band = spec[dir];
  const idx = ((slotIndex % band.length) + band.length) % band.length;
  return band[idx];
}

export function checkNoFlyZones(a, b, altitudeM, hazards = null) {
  const zones = hazards?.no_fly_zones ?? [];
  if (!zones.length) return [];
  const hits = [];
  const useGeo = (
    a && b &&
    Number.isFinite(a.lat) && Number.isFinite(a.lon) &&
    Number.isFinite(b.lat) && Number.isFinite(b.lon)
  );
  for (const nfz of zones) {
    if (Number.isFinite(nfz.min_altitude_m) && Number.isFinite(altitudeM) && altitudeM < nfz.min_altitude_m) {
      continue;
    }
    if (Number.isFinite(nfz.max_altitude_m) && Number.isFinite(altitudeM) && altitudeM > nfz.max_altitude_m) {
      continue;
    }
    let minDist;
    if (useGeo && Number.isFinite(nfz.lat) && Number.isFinite(nfz.lon)) {
      minDist = Infinity;
      const samples = 16;
      for (let s = 0; s <= samples; s++) {
        const pt = interpolatePosition(a, b, s / samples);
        const d = haversineKm(pt.lat, pt.lon, nfz.lat, nfz.lon);
        if (d < minDist) minDist = d;
      }
    } else {
      minDist = distPointToSeg(nfz.x, nfz.y, a.x, a.y, b.x, b.y);
    }
    if (minDist < nfz.radius) {
      hits.push({
        zone_id: nfz.id,
        label: nfz.label,
        min_distance_km: round(minDist, 3),
        radius_km: nfz.radius,
      });
    }
  }
  return hits;
}

export function extractAerialSegments(problem, routesObj) {
  const nodeMap = new Map([
    [problem.depot.id, problem.depot],
    ...problem.customers.map((c) => [c.id, c]),
    ...problem.stations.map((s) => [s.id, s]),
  ]);
  const vehMap = new Map(problem.vehicles.map((v) => [v.id, v]));
  const segs = [];

  for (const [vid, r] of Object.entries(routesObj ?? {})) {
    const vehicle = vehMap.get(vid);
    if (!vehicle || !isAerialMode(vehicle.mode)) continue;
    const events = r?.events ?? [];
    for (let i = 1; i < events.length; i++) {
      const prevEv = events[i - 1];
      const ev = events[i];
      const a = nodeMap.get(prevEv.node_id);
      const b = nodeMap.get(ev.node_id);
      if (!a || !b) continue;
      const bearing = bearingDeg(a, b);
      const dir = headingDirection(bearing);
      const alt = Number.isFinite(ev.altitude_m) ? ev.altitude_m : flightLevelForBearing(bearing, vehicle.mode, 0);
      segs.push({
        vid,
        mode: vehicle.mode,
        eventIndex: i,
        from_id: a.id,
        to_id: b.id,
        a,
        b,
        bearing_deg: bearing,
        heading_dir: dir,
        altitude_m: alt,
        flight_level: formatFlightLevel(alt, vehicle.mode),
        t_start: prevEv.departure_min,
        t_end: ev.arrival_min,
      });
    }
  }
  return segs;
}

export function minSegPairHorizontalKm(s1, s2, tStart, tEnd, samples = 24) {
  const d1 = Math.max(1e-9, s1.t_end - s1.t_start);
  const d2 = Math.max(1e-9, s2.t_end - s2.t_start);
  let minDist = Infinity;
  let minTime = tStart;
  for (let k = 0; k <= samples; k++) {
    const t = tStart + ((tEnd - tStart) * k) / samples;
    const p1 = interpolatePosition(s1.a, s1.b, (t - s1.t_start) / d1);
    const p2 = interpolatePosition(s2.a, s2.b, (t - s2.t_start) / d2);
    const dist = nodeDistKm(p1, p2);
    if (dist < minDist) {
      minDist = dist;
      minTime = t;
    }
  }
  return { minDistKm: minDist, tAtMin: minTime };
}

export function detectNoFlyViolations(problem, routesObj) {
  const segs = extractAerialSegments(problem, routesObj);
  const breaches = [];
  for (const s of segs) {
    const hits = checkNoFlyZones(s.a, s.b, s.altitude_m, problem.hazards);
    for (const h of hits) {
      breaches.push({
        vehicle_id: s.vid,
        mode: s.mode,
        leg: `${s.from_id}->${s.to_id}`,
        altitude_m: s.altitude_m,
        flight_level: s.flight_level,
        ...h,
      });
    }
  }
  return breaches;
}

export function detectAirspaceConflicts(problem, routesObj, { tol = 1e-6 } = {}) {
  const segs = extractAerialSegments(problem, routesObj);
  const conflicts = [];

  for (let i = 0; i < segs.length; i++) {
    for (let j = i + 1; j < segs.length; j++) {
      const s1 = segs[i];
      const s2 = segs[j];
      if (s1.vid === s2.vid) continue;
      const tStart = Math.max(s1.t_start, s2.t_start);
      const tEnd = Math.min(s1.t_end, s2.t_end);
      if (tEnd <= tStart + tol) continue;

      const sepVertM = Math.max(
        FLIGHT_LEVELS[s1.mode]?.sep_vert_m ?? 25.0,
        FLIGHT_LEVELS[s2.mode]?.sep_vert_m ?? 25.0,
      );
      if (Math.abs(s1.altitude_m - s2.altitude_m) >= sepVertM - tol) continue;

      const sepHorizKm = s1.mode === 'cargo_plane' || s2.mode === 'cargo_plane'
        ? FLIGHT_LEVELS.cargo_plane.sep_horiz_km
        : FLIGHT_LEVELS.drone.sep_horiz_km;
      const { minDistKm, tAtMin } = minSegPairHorizontalKm(s1, s2, tStart, tEnd);
      if (minDistKm < sepHorizKm - tol) {
        conflicts.push({
          vehicle_a: s1.vid,
          vehicle_b: s2.vid,
          mode_a: s1.mode,
          mode_b: s2.mode,
          leg_a: `${s1.from_id}->${s1.to_id}`,
          leg_b: `${s2.from_id}->${s2.to_id}`,
          altitude_a_m: s1.altitude_m,
          altitude_b_m: s2.altitude_m,
          flight_level_a: s1.flight_level,
          flight_level_b: s2.flight_level,
          min_horizontal_km: round(minDistKm, 3),
          required_horizontal_km: sepHorizKm,
          vertical_diff_m: round(Math.abs(s1.altitude_m - s2.altitude_m), 1),
          required_vertical_m: sepVertM,
          conflict_time_min: round(tAtMin, 2),
        });
      }
    }
  }
  return conflicts;
}

export function resolveAirspaceConflicts(problem, routesMapOrObj) {
  const isMap = routesMapOrObj instanceof Map;
  const entries = isMap ? [...routesMapOrObj.entries()] : Object.entries(routesMapOrObj ?? {});
  const routesObj = {};
  for (const [vid, r] of entries) {
    if (!r || !r.events || r.events.length < 2) continue;
    routesObj[vid] = {
      ...r,
      events: r.events.map((ev) => ({ ...ev })),
    };
  }

  const nodeMap = new Map([
    [problem.depot.id, problem.depot],
    ...problem.customers.map((c) => [c.id, c]),
    ...problem.stations.map((s) => [s.id, s]),
  ]);
  const vehMap = new Map(problem.vehicles.map((v) => [v.id, v]));

  // Initial directional stratification (Eastbound odd, Westbound even)
  for (const [vid, r] of Object.entries(routesObj)) {
    const vehicle = vehMap.get(vid);
    if (!vehicle || !isAerialMode(vehicle.mode)) continue;
    for (let i = 1; i < r.events.length; i++) {
      const a = nodeMap.get(r.events[i - 1].node_id);
      const b = nodeMap.get(r.events[i].node_id);
      if (!a || !b) continue;
      const bearing = bearingDeg(a, b);
      const dir = headingDirection(bearing);
      const alt = Number.isFinite(r.events[i].altitude_m)
        ? r.events[i].altitude_m
        : flightLevelForBearing(bearing, vehicle.mode, 0);
      r.events[i].altitude_m = alt;
      r.events[i].flight_level = formatFlightLevel(alt, vehicle.mode);
      r.events[i].bearing_deg = round(bearing, 1);
      r.events[i].heading_dir = dir;
    }
  }

  const initialConflicts = detectAirspaceConflicts(problem, routesObj);
  const actions = [];
  let totalHoldMinutes = 0;

  const shiftRouteFrom = (route, eventIdx, deltaMin, vehicle) => {
    const prevEv = route.events[eventIdx - 1];
    for (let k = eventIdx; k < route.events.length; k++) {
      const ev = route.events[k];
      const nd = nodeMap.get(ev.node_id);
      if (ev.kind === 'customer' && nd && ev.arrival_min + deltaMin > nd.due_time + 1e-6) {
        return false;
      }
      if ((ev.kind === 'depot_return' || ev.kind === 'hub_return') && ev.arrival_min + deltaMin > vehicle.max_route_minutes + 1e-6) {
        return false;
      }
    }
    prevEv.departure_min += deltaMin;
    prevEv.hold_minutes = (prevEv.hold_minutes ?? 0) + deltaMin;
    for (let k = eventIdx; k < route.events.length; k++) {
      route.events[k].arrival_min += deltaMin;
      route.events[k].departure_min += deltaMin;
    }
    route.hold_minutes = (route.hold_minutes ?? 0) + deltaMin;
    route.finish_minutes = route.events[route.events.length - 1].arrival_min;
    return true;
  };

  for (let pass = 0; pass < 24; pass++) {
    const segs = extractAerialSegments(problem, routesObj).sort((a, b) => a.t_start - b.t_start);
    const accepted = [];
    let changed = false;

    for (const seg of segs) {
      const hasConflictWithAccepted = (candAlt) => {
        const testSeg = { ...seg, altitude_m: candAlt };
        for (const acc of accepted) {
          if (acc.vid === testSeg.vid) continue;
          const t0 = Math.max(acc.t_start, testSeg.t_start);
          const t1 = Math.min(acc.t_end, testSeg.t_end);
          if (t1 <= t0 + 1e-6) continue;
          const sepVertM = Math.max(
            FLIGHT_LEVELS[acc.mode]?.sep_vert_m ?? 25.0,
            FLIGHT_LEVELS[testSeg.mode]?.sep_vert_m ?? 25.0,
          );
          if (Math.abs(acc.altitude_m - testSeg.altitude_m) >= sepVertM - 1e-6) continue;
          const sepHorizKm = (acc.mode === 'cargo_plane' || testSeg.mode === 'cargo_plane')
            ? FLIGHT_LEVELS.cargo_plane.sep_horiz_km
            : FLIGHT_LEVELS.drone.sep_horiz_km;
          const { minDistKm } = minSegPairHorizontalKm(acc, testSeg, t0, t1);
          if (minDistKm < sepHorizKm - 1e-6) return true;
        }
        return false;
      };

      const nfzHit = checkNoFlyZones(seg.a, seg.b, seg.altitude_m, problem.hazards).length > 0;
      if (!nfzHit && !hasConflictWithAccepted(seg.altitude_m)) {
        accepted.push(seg);
        continue;
      }

      // Strategy 1: reassign directional flight level in vehicle's heading band
      const spec = FLIGHT_LEVELS[seg.mode];
      const band = spec[seg.heading_dir];
      const route = routesObj[seg.vid];
      let resolved = false;
      for (const alt of band) {
        if (Math.abs(alt - seg.altitude_m) < 1e-3) continue;
        if (checkNoFlyZones(seg.a, seg.b, alt, problem.hazards).length > 0) continue;
        if (!hasConflictWithAccepted(alt)) {
          const oldFl = seg.flight_level;
          seg.altitude_m = alt;
          seg.flight_level = formatFlightLevel(alt, seg.mode);
          route.events[seg.eventIndex].altitude_m = alt;
          route.events[seg.eventIndex].flight_level = seg.flight_level;
          actions.push({
            type: nfzHit ? 'nfz_altitude_avoid' : 'altitude_reassign',
            vehicle_id: seg.vid,
            leg: `${seg.from_id}->${seg.to_id}`,
            from_flight_level: oldFl,
            to_flight_level: seg.flight_level,
          });
          accepted.push(seg);
          resolved = true;
          changed = true;
          break;
        }
      }

      // Strategy 2: departure holding delay (hold_minutes)
      if (!resolved && !nfzHit) {
        const vehicle = vehMap.get(seg.vid);
        const step = spec.hold_step_min;
        for (let delay = step; delay <= 360; delay += step) {
          const shiftedSeg = { ...seg, t_start: seg.t_start + delay, t_end: seg.t_end + delay };
          const stillConflicts = accepted.some((acc) => {
            if (acc.vid === shiftedSeg.vid) return false;
            const t0 = Math.max(acc.t_start, shiftedSeg.t_start);
            const t1 = Math.min(acc.t_end, shiftedSeg.t_end);
            if (t1 <= t0 + 1e-6) return false;
            const sepVertM = Math.max(
              FLIGHT_LEVELS[acc.mode]?.sep_vert_m ?? 25.0,
              FLIGHT_LEVELS[shiftedSeg.mode]?.sep_vert_m ?? 25.0,
            );
            if (Math.abs(acc.altitude_m - shiftedSeg.altitude_m) >= sepVertM - 1e-6) return false;
            const sepHorizKm = (acc.mode === 'cargo_plane' || shiftedSeg.mode === 'cargo_plane')
              ? FLIGHT_LEVELS.cargo_plane.sep_horiz_km
              : FLIGHT_LEVELS.drone.sep_horiz_km;
            return minSegPairHorizontalKm(acc, shiftedSeg, t0, t1).minDistKm < sepHorizKm - 1e-6;
          });
          if (!stillConflicts) {
            if (shiftRouteFrom(route, seg.eventIndex, delay, vehicle)) {
              totalHoldMinutes += delay;
              actions.push({
                type: 'hold_delay',
                vehicle_id: seg.vid,
                leg: `${seg.from_id}->${seg.to_id}`,
                hold_minutes: delay,
              });
              seg.t_start = shiftedSeg.t_start;
              seg.t_end = shiftedSeg.t_end;
              accepted.push(seg);
              changed = true;
              break;
            }
          }
        }
        if (!changed) accepted.push(seg);
      } else if (!resolved) {
        accepted.push(seg);
      }
    }

    if (!changed) break;
  }

  const remainingConflicts = detectAirspaceConflicts(problem, routesObj);
  const noFlyViolations = detectNoFlyViolations(problem, routesObj);
  const activeLevels = [...new Set(
    extractAerialSegments(problem, routesObj).map((s) => `${s.mode}:${s.flight_level}`),
  )].sort();

  const resolvedMap = isMap ? new Map(Object.entries(routesObj)) : routesObj;
  return {
    routes: resolvedMap,
    report: {
      initial_conflicts: initialConflicts.length,
      conflicts_resolved: Math.max(0, initialConflicts.length - remainingConflicts.length),
      remaining_conflicts: remainingConflicts.length,
      no_fly_violations: noFlyViolations.length,
      total_hold_minutes: round(totalHoldMinutes, 2),
      active_flight_levels: activeLevels,
      actions,
      conflicts: remainingConflicts,
      no_fly_breaches: noFlyViolations,
      airspace_safe: remainingConflicts.length === 0 && noFlyViolations.length === 0,
    },
  };
}
