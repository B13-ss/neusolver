/**
 * NeuSolver 2.0 — Pure Time-Based Fleet Simulation Engine.
 * Computes exact per-vehicle position, heading, speed, energy/fuel, payload,
 * destination, and status at any simulation timestamp `timeMin`.
 * Safe to import in both browser ES modules and Node.js unit tests.
 */

export const VEHICLE_TYPE_ICONS = {
  ev_truck: '🚚',
  ice_truck: '🚛',
  cargo_plane: '✈️',
  drone: '🚁',
};

export const VEHICLE_MODE_LABELS = {
  ev_truck: 'EV Truck',
  ice_truck: 'ICE Truck',
  cargo_plane: 'Cargo Aircraft',
  drone: 'Delivery Drone',
};

export const VEHICLE_MODE_COLORS = {
  ev_truck: '#10B981',
  ice_truck: '#F97316',
  cargo_plane: '#38BDF8',
  drone: '#A78BFA',
};

export function formatSimClock(minutes) {
  const m = Math.max(0, Number(minutes) || 0);
  const days = Math.floor(m / 1440);
  const hrs = Math.floor((m % 1440) / 60);
  const mins = Math.floor(m % 60);
  const hh = String(hrs).padStart(2, '0');
  const mm = String(mins).padStart(2, '0');
  return days > 0 ? `D${days + 1} ${hh}:${mm}` : `${hh}:${mm}`;
}

export function getMaxSimulationTime(result) {
  let maxT = 0;
  for (const r of Object.values(result?.routes ?? {})) {
    for (const ev of r?.events ?? []) {
      if (Number.isFinite(ev.departure_min)) maxT = Math.max(maxT, ev.departure_min);
      if (Number.isFinite(ev.arrival_min)) maxT = Math.max(maxT, ev.arrival_min);
    }
  }
  return maxT > 0 ? maxT : 60;
}

export function computeCurvedGeoArc(a, b, steps = 20) {
  const lat1 = a.lat, lon1 = a.lon, lat2 = b.lat, lon2 = b.lon;
  const dLat = lat2 - lat1;
  const dLon = lon2 - lon1;
  const dist = Math.hypot(dLat, dLon);
  if (dist < 1e-4) return [[lat1, lon1], [lat2, lon2]];
  const curvature = Math.min(0.18, 0.08 + dist * 0.002);
  const midLat = (lat1 + lat2) / 2 - dLon * curvature;
  const midLon = (lon1 + lon2) / 2 + dLat * curvature;
  const pts = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const inv = 1 - t;
    pts.push([
      inv * inv * lat1 + 2 * inv * t * midLat + t * t * lat2,
      inv * inv * lon1 + 2 * inv * t * midLon + t * t * lon2,
    ]);
  }
  return pts;
}

export function samplePolylineAt(pts, frac) {
  if (!pts?.length) return { lat: 0, lon: 0, bearingDeg: 0 };
  if (pts.length === 1) return { lat: pts[0][0], lon: pts[0][1], bearingDeg: 0 };
  const t = Math.max(0, Math.min(1, frac));
  const scaled = t * (pts.length - 1);
  const i = Math.min(pts.length - 2, Math.floor(scaled));
  const local = scaled - i;
  const p1 = pts[i];
  const p2 = pts[i + 1];
  const lat = p1[0] + (p2[0] - p1[0]) * local;
  const lon = p1[1] + (p2[1] - p1[1]) * local;
  const midLatRad = (((p1[0] + p2[0]) / 2) * Math.PI) / 180;
  const dy = p2[0] - p1[0];
  const dx = (p2[1] - p1[1]) * Math.cos(midLatRad);
  const bearingDeg = ((Math.atan2(dx, dy) * 180) / Math.PI + 360) % 360;
  return { lat, lon, bearingDeg };
}

function buildNodeMap(problem) {
  const m = new Map();
  if (!problem) return m;
  if (problem.depot) m.set(problem.depot.id, problem.depot);
  for (const s of problem.stations ?? []) m.set(s.id, s);
  for (const c of problem.customers ?? []) m.set(c.id, c);
  return m;
}

function getVehicleHome(veh, problem, nodeMap) {
  if (veh.home_node_id && nodeMap.has(veh.home_node_id)) return nodeMap.get(veh.home_node_id);
  return problem.depot;
}

export function getVehicleStateAtTime(veh, route, problem, result, timeMin) {
  const nodeMap = buildNodeMap(problem);
  const mode = veh.mode ?? route?.mode ?? 'ev_truck';
  const isFuel = mode === 'ice_truck' || mode === 'cargo_plane';
  const icon = VEHICLE_TYPE_ICONS[mode] ?? '🚚';
  const color = VEHICLE_MODE_COLORS[mode] ?? '#10B981';
  const cap = Number(veh.battery_kwh ?? veh.fuel_liters ?? 100);
  const home = getVehicleHome(veh, problem, nodeMap);

  const base = {
    id: veh.id,
    mode,
    modeLabel: VEHICLE_MODE_LABELS[mode] ?? mode,
    icon,
    color,
    isFuel,
    energyCap: cap,
    energyUnit: isFuel ? 'L' : 'kWh',
    capacity: Number(veh.capacity ?? 0),
    stopsTotal: route?.customer_order?.length ?? 0,
    stopsDone: 0,
    distanceKm: Number(route?.distance_km ?? 0),
    homeNodeId: home?.id ?? null,
    destinationNodeId: route?.customer_order?.[route.customer_order.length - 1] ?? home?.id ?? null,
    nextStopId: null,
    fromNodeId: home?.id ?? null,
    toNodeId: home?.id ?? null,
    lat: home?.lat ?? null,
    lon: home?.lon ?? null,
    x: home?.x ?? 0,
    y: home?.y ?? 0,
    bearingDeg: 0,
    speedKmph: 0,
    energyOrFuel: Number(veh.initial_charge_kwh ?? cap),
    energyPct: Math.round((Number(veh.initial_charge_kwh ?? cap) / Math.max(cap, 1e-6)) * 100),
    payload: 0,
    altitudeM: mode === 'cargo_plane' ? (veh.cruise_altitude_m ?? 10670) : (mode === 'drone' ? (veh.cruise_altitude_m ?? 180) : null),
    flightLevel: null,
    status: 'idle',
    legProgress: 0,
    progressPct: 0,
  };

  if (!route || !Array.isArray(route.events) || route.events.length === 0) {
    return base;
  }

  const events = route.events;
  const routingPolys = result?.metadata?.routing_polylines ?? {};
  const finishMin = Number(events[events.length - 1].departure_min ?? events[events.length - 1].arrival_min ?? 0);
  const t = Math.max(0, Number(timeMin) || 0);
  const totalStops = route.customer_order?.length ?? 0;

  base.progressPct = finishMin > 0 ? Math.min(100, Math.round((t / finishMin) * 100)) : 100;

  // Before departure
  if (t <= Number(events[0].departure_min ?? 0)) {
    const startNode = nodeMap.get(events[0].node_id) ?? home;
    base.lat = startNode?.lat ?? base.lat;
    base.lon = startNode?.lon ?? base.lon;
    base.x = startNode?.x ?? base.x;
    base.y = startNode?.y ?? base.y;
    base.fromNodeId = events[0].node_id;
    base.toNodeId = events[1]?.node_id ?? events[0].node_id;
    base.nextStopId = events.find((e) => e.kind === 'customer')?.node_id ?? base.toNodeId;
    base.energyOrFuel = Number(events[0].battery_departure_kwh ?? cap);
    base.energyPct = Math.max(0, Math.min(100, Math.round((base.energyOrFuel / Math.max(cap, 1e-6)) * 100)));
    base.payload = Number(route.load ?? 0);
    base.status = t > 0 ? 'holding' : 'ready';
    return base;
  }

  // After completion
  if (t >= finishMin) {
    const endEv = events[events.length - 1];
    const endNode = nodeMap.get(endEv.node_id) ?? home;
    base.lat = endNode?.lat ?? base.lat;
    base.lon = endNode?.lon ?? base.lon;
    base.x = endNode?.x ?? base.x;
    base.y = endNode?.y ?? base.y;
    base.fromNodeId = endEv.node_id;
    base.toNodeId = endEv.node_id;
    base.nextStopId = null;
    base.stopsDone = totalStops;
    base.energyOrFuel = Number(endEv.battery_departure_kwh ?? endEv.battery_arrival_kwh ?? 0);
    base.energyPct = Math.max(0, Math.min(100, Math.round((base.energyOrFuel / Math.max(cap, 1e-6)) * 100)));
    base.payload = 0;
    base.status = 'completed';
    base.progressPct = 100;
    return base;
  }

  let servedSoFar = 0;
  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    const arr = Number(ev.arrival_min ?? 0);
    const dep = Number(ev.departure_min ?? arr);
    const node = nodeMap.get(ev.node_id) ?? home;

    if (t >= arr && t <= dep) {
      const dur = Math.max(1e-6, dep - arr);
      const localFrac = (t - arr) / dur;
      const eArr = Number(ev.battery_arrival_kwh ?? cap);
      const eDep = Number(ev.battery_departure_kwh ?? eArr);
      const eNow = eArr + (eDep - eArr) * localFrac;
      base.lat = node?.lat ?? base.lat;
      base.lon = node?.lon ?? base.lon;
      base.x = node?.x ?? base.x;
      base.y = node?.y ?? base.y;
      base.fromNodeId = ev.node_id;
      base.toNodeId = events[i + 1]?.node_id ?? ev.node_id;
      base.nextStopId = events.slice(i + 1).find((e) => e.kind === 'customer')?.node_id ?? base.toNodeId;
      base.stopsDone = servedSoFar + (ev.kind === 'customer' ? 1 : 0);
      base.energyOrFuel = eNow;
      base.energyPct = Math.max(0, Math.min(100, Math.round((eNow / Math.max(cap, 1e-6)) * 100)));
      base.payload = Math.max(0, Number(route.load ?? 0) - Number(ev.load_after ?? 0));
      base.flightLevel = ev.flight_level ?? null;
      base.status = ev.kind === 'charge' || ev.kind === 'battery_swap'
        ? 'charging'
        : (ev.kind === 'refuel' || ev.kind === 'airport_stop'
          ? 'refueling'
          : (ev.kind === 'customer' ? 'serving' : 'holding'));
      base.legProgress = localFrac;
      return base;
    }

    if (ev.kind === 'customer') servedSoFar++;

    if (i < events.length - 1) {
      const nxtEv = events[i + 1];
      const nxtArr = Number(nxtEv.arrival_min ?? dep);
      if (t > dep && t < nxtArr) {
        const legDur = Math.max(1e-6, nxtArr - dep);
        const frac = (t - dep) / legDur;
        const aNode = node;
        const bNode = nodeMap.get(nxtEv.node_id) ?? home;
        const eStart = Number(ev.battery_departure_kwh ?? cap);
        const eEnd = Number(nxtEv.battery_arrival_kwh ?? eStart);
        const eNow = eStart + (eEnd - eStart) * frac;
        base.energyOrFuel = eNow;
        base.energyPct = Math.max(0, Math.min(100, Math.round((eNow / Math.max(cap, 1e-6)) * 100)));
        base.payload = Math.max(0, Number(route.load ?? 0) - Number(ev.load_after ?? 0));
        base.fromNodeId = ev.node_id;
        base.toNodeId = nxtEv.node_id;
        base.nextStopId = events.slice(i + 1).find((e) => e.kind === 'customer')?.node_id ?? nxtEv.node_id;
        base.stopsDone = servedSoFar;
        base.speedKmph = Number(veh.cruise_speed_kmph ?? veh.speed_kmph ?? 70);
        base.altitudeM = Number.isFinite(nxtEv.altitude_m) ? nxtEv.altitude_m : base.altitudeM;
        base.flightLevel = nxtEv.flight_level ?? null;
        base.status = 'en_route';
        base.legProgress = frac;

        if (Number.isFinite(aNode?.lat) && Number.isFinite(aNode?.lon) && Number.isFinite(bNode?.lat) && Number.isFinite(bNode?.lon)) {
          const roadKey = `${aNode.id}->${bNode.id}`;
          const pts = (mode === 'ev_truck' || mode === 'ice_truck') && Array.isArray(routingPolys[roadKey]) && routingPolys[roadKey].length >= 2
            ? routingPolys[roadKey]
            : (mode === 'cargo_plane' ? computeCurvedGeoArc(aNode, bNode, 24) : [[aNode.lat, aNode.lon], [bNode.lat, bNode.lon]]);
          const sample = samplePolylineAt(pts, frac);
          base.lat = sample.lat;
          base.lon = sample.lon;
          base.bearingDeg = sample.bearingDeg;
        }
        base.x = (aNode?.x ?? 0) + ((bNode?.x ?? 0) - (aNode?.x ?? 0)) * frac;
        base.y = (aNode?.y ?? 0) + ((bNode?.y ?? 0) - (aNode?.y ?? 0)) * frac;
        return base;
      }
    }
  }

  return base;
}

export function getFleetStateAtTime(problem, result, timeMin) {
  const vehicles = problem?.vehicles ?? [];
  const routes = result?.routes ?? {};
  return vehicles.map((v) => getVehicleStateAtTime(v, routes[v.id], problem, result, timeMin));
}

/**
 * Picks the earliest timestamp where the maximum number of vehicles are
 * simultaneously active (en_route / serving / charging), giving a vibrant,
 * meaningful first impression instead of loading when most routes are finished.
 */
export function findBestShowcaseTime(problem, result) {
  const routes = Object.values(result?.routes ?? {});
  if (!routes.length || !problem?.vehicles?.length) return 0;

  const candidates = new Set();
  for (const r of routes) {
    const events = r?.events ?? [];
    for (let i = 0; i < events.length - 1; i++) {
      const dep = Number(events[i].departure_min ?? 0);
      const arr = Number(events[i + 1].arrival_min ?? dep);
      if (arr > dep + 0.5) {
        candidates.add(Math.round((dep + arr) * 0.5));
        candidates.add(Math.round(dep + (arr - dep) * 0.25));
      }
    }
  }
  if (!candidates.size) return 0;

  const sorted = [...candidates].sort((a, b) => a - b);
  // Sample at most 36 evenly distributed timestamps for O(1) speed
  const step = Math.max(1, Math.floor(sorted.length / 36));
  let bestT = sorted[0];
  let bestScore = -1;
  for (let idx = 0; idx < sorted.length; idx += step) {
    const t = sorted[idx];
    const fleet = getFleetStateAtTime(problem, result, t);
    let score = 0;
    const activeModes = new Set();
    for (const vs of fleet) {
      if (vs.status === 'en_route') {
        score += 3;
        activeModes.add(vs.mode);
      } else if (vs.status === 'serving' || vs.status === 'charging' || vs.status === 'refueling') {
        score += 1.5;
        activeModes.add(vs.mode);
      }
    }
    score += activeModes.size * 2;
    if (score > bestScore) {
      bestScore = score;
      bestT = t;
    }
  }
  return bestT;
}

/**
 * Pure screen-space fan-out resolver so co-located vehicle badges at a hub
 * never stack identically on top of each other.
 * Returns Map<id, { dx, dy, stacked }> in pixels.
 */
export function computeMarkerSpreadOffsets(points, thresholdPx = 56, radiusPx = 54) {
  const offsets = new Map();
  if (!Array.isArray(points) || points.length === 0) return offsets;

  const visited = new Set();
  for (let i = 0; i < points.length; i++) {
    const seed = points[i];
    if (visited.has(seed.id)) continue;
    const cluster = [seed];
    visited.add(seed.id);
    for (let j = i + 1; j < points.length; j++) {
      const cand = points[j];
      if (visited.has(cand.id)) continue;
      if (Math.hypot(cand.px - seed.px, cand.py - seed.py) <= thresholdPx) {
        cluster.push(cand);
        visited.add(cand.id);
      }
    }
    if (cluster.length === 1) {
      offsets.set(cluster[0].id, { dx: 0, dy: 0, stacked: false });
    } else if (cluster.length === 2) {
      offsets.set(cluster[0].id, { dx: -52, dy: -22, stacked: true });
      offsets.set(cluster[1].id, { dx: 52, dy: 22, stacked: true });
    } else {
      const rx = radiusPx + Math.min(48, (cluster.length - 2) * 14);
      const ry = Math.round(radiusPx * 0.68) + Math.min(28, (cluster.length - 2) * 10);
      cluster.forEach((pt, idx) => {
        const angle = (idx / cluster.length) * Math.PI * 2 - Math.PI / 2;
        offsets.set(pt.id, {
          dx: Math.round(Math.cos(angle) * rx),
          dy: Math.round(Math.sin(angle) * ry),
          stacked: true,
        });
      });
    }
  }
  return offsets;
}

/**
 * Generates clean human-readable time axis ticks for the proportional Gantt drawer.
 */
export function generateTimeTicks(maxTimeMin, count = 6) {
  const maxT = Math.max(10, Number(maxTimeMin) || 60);
  const n = Math.max(2, Math.min(12, count));
  const ticks = [];
  for (let i = 0; i < n; i++) {
    const frac = i / (n - 1);
    const t = frac * maxT;
    ticks.push({
      min: t,
      pct: Math.round(frac * 1000) / 10,
      label: formatSimClock(t),
    });
  }
  return ticks;
}

