/**
 * NeuSolver v1.1.0 (NOVA Route) — Neuro-Symbolic Multi-Modal Solver:
 * Contextual Bandit ALNS + Physics-GNN 10-feature guidance + Risk/Pareto router +
 * Route-Pool Set-Partitioning + Cooperative Intermodal Transshipment & Tandem Drone Sync +
 * OSRM Road Routing + Exact Binary Branch-and-Bound MILP.
 */

import {
  buildNeuroSymbolicGuidance,
  computePhysicsEdgeMatrices,
  finiteMatrixToJson,
  usableBatteryFraction,
} from '../../physics.js';
import {
  DESTROY_OPS,
  INFRA_NODE_KINDS,
  REPAIR_OPS,
  boundedSet,
  createRng,
  getEffectiveBatteryKwh,
  getVehicleHomeNode,
  isAerialMode,
  isFuelMode,
  isStationCompatible,
  loadBanditPriors,
  nodeDistKm,
  resolvePhysicsParams,
  round,
  vehicleCanServeCustomer,
} from './models.js';
import {
  computeArcHazard,
  computeArcPhysics,
  stationEventKind,
  stationRefillDurationMinutes,
} from './physics.js';
import {
  flightLevelForBearing,
  formatFlightLevel,
  resolveAirspaceConflicts,
} from './airspace.js';
import { auditSolution } from './auditor.js';
import {
  createRoutingContext,
  fetchSolvedPolylines,
  resolveRouting,
} from './routing_provider.js';

/**
 * 10-feature Physics-GNN edge probability scorer.
 */
export function buildEdgeFeaturesAndScores(problem, neuralWeight = 0.45, physicsParams = null, routingContext = null) {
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
      const osrmArc = routingContext?.getArc?.(nodes[i].id, nodes[j].id);
      const d = osrmArc ? osrmArc.km : nodeDistKm(nodes[i], nodes[j]) * problem.road_factor;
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
      const phys = computeArcPhysics(
        a, b, v0.capacity * 0.5, v0, problem.road_factor, problem.hazards, true, physicsParams, 0.8, routingContext,
      );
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
  constructor(problem, { useTerrain = true, physicsParams = null, routingContext = null } = {}) {
    this.problem = problem;
    this.useTerrain = useTerrain;
    this.physicsParams = physicsParams;
    this.routingContext = routingContext;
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

  activeStationsFor(vehicle) {
    return this.activeStations.filter((s) => isStationCompatible(vehicle, s));
  }

  homeNode(vehicle) {
    return getVehicleHomeNode(vehicle, this.problem, this.nodeById);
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
      this.routingContext,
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
    const compatStations = this.activeStationsFor(vehicle);
    if (!compatStations.length) {
      boundedSet(this._baseBoundCache, key, false);
      return false;
    }
    const seen = new Set([start.id]);
    const q = [start];
    const nodes = [...compatStations, target];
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

    const compatStations = this.activeStationsFor(vehicle);
    const useExactCache = vehicle.energy_load_factor === 0.0 && !this.useTerrain && !this.physicsParams && !this.routingContext?.getArc && (vehicle.mode ?? 'ev_truck') === 'ev_truck';
    const key = `${vehicle.id}|${start.id}|${target.id}|${Math.round(availableKwh * 1e3)}|${nextTarget ? nextTarget.id : ''}`;
    if (useExactCache && this._pathCache.has(key)) return this._pathCache.get(key);

    const effBatt = this.effectiveBatteryKwh(vehicle);
    const usable = effBatt - vehicle.reserve_kwh;
    const direct = this.arc(start, target, remainingLoad, vehicle, soc);
    const directFeasible = !direct.blocked && direct.kwh <= availableKwh + 1e-9;
    let directHasEscape = true;
    if (directFeasible && nextTarget && target.kind === 'customer') {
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
    if (!compatStations.length) {
      if (useExactCache) boundedSet(this._pathCache, key, null);
      return null;
    }

    const best = new Map();
    const prev = new Map();
    const visited = new Set();
    const queue = [];

    for (const st of compatStations) {
      const leg = this.arc(start, st, remainingLoad, vehicle, soc);
      if (!leg.blocked && leg.kwh <= availableKwh + 1e-9) {
        best.set(st.id, leg.km);
        prev.set(st.id, null);
        queue.push([leg.km, st]);
      }
    }

    const candidates = [...compatStations, target];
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
    const mode = vehicle.mode ?? 'ev_truck';
    const aerial = isAerialMode(mode);
    const fuelMode = isFuelMode(mode);
    if (new Set(customerOrder).size !== customerOrder.length) {
      return { feasible: false, reason: 'duplicate customer in route' };
    }
    for (const cid of customerOrder) {
      const c = this.customerById.get(cid);
      if (!c) return { feasible: false, reason: 'unknown customer in route' };
      if (!vehicleCanServeCustomer(vehicle, c)) {
        return { feasible: false, reason: `mode ${mode} incompatible with customer ${cid}` };
      }
    }
    if (customerOrder.length === 0) {
      return {
        feasible: true,
        metrics: {
          vehicle_id: vehicle.id,
          mode,
          customer_order: [],
          distance_km: 0,
          drive_minutes: 0,
          charging_minutes: 0,
          waiting_minutes: 0,
          service_minutes: 0,
          hold_minutes: 0,
          finish_minutes: 0,
          energy_used_kwh: 0,
          fuel_liters_used: 0,
          kg_co2: 0,
          regen_recovered_kwh: 0,
          hvac_energy_kwh: 0,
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
    const startNode = this.homeNode(vehicle);
    let current = startNode;
    let battery = Math.min(vehicle.initial_charge_kwh, effBatt);
    let timeMin = 0;
    let distanceKm = 0;
    let driveMin = 0;
    let chargeMin = 0;
    let waitMin = 0;
    let serviceMin = 0;
    let energyUsed = 0;
    let fuelUsed = 0;
    let co2Kg = 0;
    let regenRecovered = 0;
    let hvacUsed = 0;
    let delivered = 0;
    let remainingLoad = load;

    const events = [
      {
        node_id: current.id,
        kind: current.kind === 'depot' ? 'depot' : 'hub_start',
        arrival_min: 0,
        departure_min: 0,
        battery_arrival_kwh: battery,
        battery_departure_kwh: battery,
        fuel_liters_arrival: fuelMode ? battery : null,
        fuel_liters_departure: fuelMode ? battery : null,
        load_after: 0,
        elevation_m: current.elevation_m ?? 0,
        altitude_m: aerial ? (vehicle.cruise_altitude_m ?? null) : null,
        hold_minutes: 0,
      },
    ];

    const targets = [...customerOrder.map((cid) => this.customerById.get(cid)), startNode];
    for (let tIdx = 0; tIdx < targets.length; tIdx++) {
      const target = targets[tIdx];
      const nextTarget = tIdx + 1 < targets.length ? targets[tIdx + 1] : null;
      const curSoc = Math.max(0, Math.min(1, battery / effBatt));
      const pathNodes = this.chargingPath(current, target, battery - vehicle.reserve_kwh, vehicle, nextTarget, remainingLoad, curSoc);
      if (!pathNodes) {
        return { feasible: false, reason: `energy/fuel/station/airspace path unavailable: ${current.id}->${target.id}` };
      }
      for (const wp of pathNodes) {
        const legSoc = Math.max(0, Math.min(1, battery / effBatt));
        const leg = this.arc(current, wp, remainingLoad, vehicle, legSoc);
        if (leg.blocked) {
          return {
            feasible: false,
            reason: leg.grounded
              ? `drone grounded by wind/storm (${leg.stormSeverity.toFixed(2)}): ${current.id}->${wp.id}`
              : `blocked arc violated: ${current.id}->${wp.id}`,
          };
        }
        if (battery - leg.kwh < vehicle.reserve_kwh - 1e-8) {
          return { feasible: false, reason: `energy/fuel reserve violated on ${current.id}->${wp.id}` };
        }
        const arrivalBattery = battery - leg.kwh;
        timeMin += leg.travelMin;
        distanceKm += leg.km;
        driveMin += leg.travelMin;
        energyUsed += leg.kwh;
        fuelUsed += leg.fuelLiters ?? 0;
        co2Kg += leg.co2Kg ?? 0;
        regenRecovered += leg.regenKwh;
        hvacUsed += leg.hvacKwh ?? 0;
        battery = arrivalBattery;

        const legAlt = aerial ? flightLevelForBearing(leg.bearingDeg, mode, 0) : null;
        const legFL = aerial ? formatFlightLevel(legAlt, mode) : null;

        if (wp.id === startNode.id && tIdx === targets.length - 1 && wp === target) {
          events.push({
            node_id: wp.id,
            kind: startNode.kind === 'depot' ? 'depot_return' : 'hub_return',
            arrival_min: timeMin,
            departure_min: timeMin,
            battery_arrival_kwh: battery,
            battery_departure_kwh: battery,
            fuel_liters_arrival: fuelMode ? battery : null,
            fuel_liters_departure: fuelMode ? battery : null,
            load_after: delivered,
            elevation_m: wp.elevation_m ?? 0,
            altitude_m: legAlt,
            flight_level: legFL,
            bearing_deg: round(leg.bearingDeg, 1),
            heading_dir: leg.headingDir,
            hazard_mult: leg.energyMult,
            hold_minutes: 0,
          });
        } else if (INFRA_NODE_KINDS.includes(wp.kind)) {
          if (this.disabledStations.has(wp.id)) {
            return { feasible: false, reason: `station outage violated at ${wp.id}` };
          }
          if (!isStationCompatible(vehicle, wp)) {
            return { feasible: false, reason: `incompatible station ${wp.id} (${wp.kind}) for ${mode}` };
          }
          const arrivalTime = timeMin;
          const dur = stationRefillDurationMinutes(vehicle, wp, battery, effBatt);
          timeMin += dur;
          chargeMin += dur;
          events.push({
            node_id: wp.id,
            kind: stationEventKind(vehicle, wp),
            arrival_min: arrivalTime,
            departure_min: timeMin,
            battery_arrival_kwh: arrivalBattery,
            battery_departure_kwh: effBatt,
            fuel_liters_arrival: fuelMode ? arrivalBattery : null,
            fuel_liters_departure: fuelMode ? effBatt : null,
            load_after: delivered,
            elevation_m: wp.elevation_m ?? 0,
            altitude_m: legAlt,
            flight_level: legFL,
            bearing_deg: round(leg.bearingDeg, 1),
            heading_dir: leg.headingDir,
            hazard_mult: leg.energyMult,
            hold_minutes: 0,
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
          const extraTurnaround = mode === 'cargo_plane' ? (wp.turnaround_minutes ?? vehicle.turnaround_minutes ?? 0) : 0;
          const svc = wp.service_minutes + extraTurnaround;
          timeMin += svc;
          serviceMin += svc;
          delivered += wp.demand;
          remainingLoad = Math.max(0, remainingLoad - wp.demand);
          events.push({
            node_id: wp.id,
            kind: 'customer',
            arrival_min: arrivalTime,
            departure_min: timeMin,
            battery_arrival_kwh: battery,
            battery_departure_kwh: battery,
            fuel_liters_arrival: fuelMode ? battery : null,
            fuel_liters_departure: fuelMode ? battery : null,
            load_after: delivered,
            elevation_m: wp.elevation_m ?? 0,
            altitude_m: legAlt,
            flight_level: legFL,
            bearing_deg: round(leg.bearingDeg, 1),
            heading_dir: leg.headingDir,
            hazard_mult: leg.energyMult,
            hold_minutes: 0,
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
        mode,
        customer_order: [...customerOrder],
        distance_km: distanceKm,
        drive_minutes: driveMin,
        charging_minutes: chargeMin,
        waiting_minutes: waitMin,
        service_minutes: serviceMin,
        hold_minutes: 0,
        finish_minutes: timeMin,
        energy_used_kwh: energyUsed,
        fuel_liters_used: fuelUsed,
        kg_co2: co2Kg,
        regen_recovered_kwh: regenRecovered,
        hvac_energy_kwh: hvacUsed,
        load,
        events,
      },
    };
  }
}

/**
 * Synchronize cooperative intermodal handoffs (cargo_plane -> truck -> tandem drone)
 * by applying exact precedence delays (`hold_minutes`) without breaking travel-time continuity.
 */
export function applyIntermodalSync(problem, routesObj) {
  const links = problem.intermodal_links ?? [];
  if (!links.length) {
    return { handoffs: [], tandem_events: [] };
  }

  const shiftFromEvent = (route, evIdx, deltaMin) => {
    if (deltaMin <= 1e-6) return;
    const ev = route.events[evIdx];
    ev.departure_min += deltaMin;
    ev.hold_minutes = (ev.hold_minutes ?? 0) + deltaMin;
    for (let k = evIdx + 1; k < route.events.length; k++) {
      route.events[k].arrival_min += deltaMin;
      route.events[k].departure_min += deltaMin;
    }
    route.hold_minutes = (route.hold_minutes ?? 0) + deltaMin;
    route.finish_minutes = route.events[route.events.length - 1].arrival_min;
  };

  const handoffs = [];
  const tandemEvents = [];

  for (let pass = 0; pass < 4; pass++) {
    let anyShifted = false;

    for (const lk of links) {
      if (lk.type === 'transfer') {
        const inRoute = routesObj[lk.inbound_vehicle_id];
        const outRoute = routesObj[lk.outbound_vehicle_id];
        if (!inRoute?.events?.length || !outRoute?.events?.length) continue;
        const inEv = inRoute.events.find(
          (e) => e.node_id === lk.inbound_node_id && ['customer', 'airport_stop', 'transfer_hub', 'depot_return', 'hub_return'].includes(e.kind),
        ) ?? inRoute.events.find((e) => e.node_id === lk.inbound_node_id);
        const outIdx = outRoute.events.findIndex(
          (e) => e.node_id === lk.outbound_node_id && ['depot', 'hub_start', 'transfer_hub', 'customer'].includes(e.kind),
        );
        const idx = outIdx >= 0 ? outIdx : outRoute.events.findIndex((e) => e.node_id === lk.outbound_node_id);
        if (!inEv || idx < 0) continue;
        const outEv = outRoute.events[idx];
        const requiredDep = inEv.arrival_min + lk.transfer_minutes;
        if (outEv.departure_min + 1e-6 < requiredDep) {
          shiftFromEvent(outRoute, idx, requiredDep - outEv.departure_min);
          anyShifted = true;
        }
        if (pass === 0 || !anyShifted) {
          outEv.sync_role = 'transfer_outbound';
          inEv.sync_role = inEv.sync_role ?? 'transfer_inbound';
        }
      } else if (lk.type === 'tandem_drone') {
        const carrierRoute = routesObj[lk.carrier_vehicle_id];
        const droneRoute = routesObj[lk.drone_vehicle_id];
        if (!carrierRoute?.events?.length || !droneRoute?.events?.length) continue;
        const cLaunchIdx = carrierRoute.events.findIndex((e) => e.node_id === lk.launch_node_id);
        const cRecIdx = carrierRoute.events.findIndex((e) => e.node_id === lk.recover_node_id);
        if (cLaunchIdx < 0 || cRecIdx < 0) continue;

        const cLaunchEv = carrierRoute.events[cLaunchIdx];
        const dLaunchEv = droneRoute.events[0];
        if (dLaunchEv.node_id === lk.launch_node_id) {
          const minLaunch = cLaunchEv.arrival_min + lk.launch_buffer_minutes;
          if (dLaunchEv.departure_min + 1e-6 < minLaunch) {
            shiftFromEvent(droneRoute, 0, minLaunch - dLaunchEv.departure_min);
            anyShifted = true;
          }
          dLaunchEv.sync_role = 'drone_launch';
          cLaunchEv.sync_role = cLaunchEv.sync_role ?? 'drone_launch';
        }

        const cRecEv = carrierRoute.events[cRecIdx];
        const dRecEv = droneRoute.events[droneRoute.events.length - 1];
        if (dRecEv.node_id === lk.recover_node_id) {
          if (cRecEv.departure_min + 1e-6 < dRecEv.arrival_min) {
            shiftFromEvent(carrierRoute, cRecIdx, dRecEv.arrival_min - cRecEv.departure_min);
            anyShifted = true;
          }
          dRecEv.sync_role = 'drone_recover';
          cRecEv.sync_role = cRecEv.sync_role === 'drone_launch' ? 'drone_launch_recover' : 'drone_recover';
        }
      }
    }

    if (!anyShifted) break;
  }

  // Record final telemetry summaries
  for (const lk of links) {
    if (lk.type === 'transfer') {
      const inRoute = routesObj[lk.inbound_vehicle_id];
      const outRoute = routesObj[lk.outbound_vehicle_id];
      const inEv = inRoute?.events?.find((e) => e.node_id === lk.inbound_node_id);
      const outEv = outRoute?.events?.find((e) => e.node_id === lk.outbound_node_id);
      if (inEv && outEv) {
        handoffs.push({
          id: lk.id,
          label: lk.label,
          node_id: lk.transfer_node_id,
          inbound_vehicle_id: lk.inbound_vehicle_id,
          outbound_vehicle_id: lk.outbound_vehicle_id,
          inbound_arrival_min: round(inEv.arrival_min, 2),
          transfer_minutes: lk.transfer_minutes,
          outbound_departure_min: round(outEv.departure_min, 2),
          slack_minutes: round(outEv.departure_min - (inEv.arrival_min + lk.transfer_minutes), 2),
        });
      }
    } else if (lk.type === 'tandem_drone') {
      const carrierRoute = routesObj[lk.carrier_vehicle_id];
      const droneRoute = routesObj[lk.drone_vehicle_id];
      const cLaunch = carrierRoute?.events?.find((e) => e.node_id === lk.launch_node_id);
      const cRec = carrierRoute?.events?.find((e) => e.node_id === lk.recover_node_id);
      const dLaunch = droneRoute?.events?.[0];
      const dRec = droneRoute?.events?.[droneRoute.events.length - 1];
      if (cLaunch && cRec && dLaunch && dRec) {
        tandemEvents.push({
          id: lk.id,
          label: lk.label,
          carrier_vehicle_id: lk.carrier_vehicle_id,
          drone_vehicle_id: lk.drone_vehicle_id,
          launch_node_id: lk.launch_node_id,
          recover_node_id: lk.recover_node_id,
          carrier_arrival_min: round(cLaunch.arrival_min, 2),
          drone_launch_min: round(dLaunch.departure_min, 2),
          drone_recover_min: round(dRec.arrival_min, 2),
          carrier_depart_min: round(cRec.departure_min, 2),
        });
      }
    }
  }

  return { handoffs, tandem_events: tandemEvents };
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

function solveSetPartitioningPool(pool, problem, maxMs = 120) {
  const startMs = Date.now();
  const nCust = problem.customers.length;
  if (nCust > 45 || pool.length < 2) return null;

  const custIdx = new Map(problem.customers.map((c, i) => [c.id, i]));
  const vehMap = new Map(problem.vehicles.map((v) => [v.id, v]));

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

  const uniqueModes = new Set(problem.vehicles.map((v) => v.mode ?? 'ev_truck'));
  if (uniqueModes.size > 1) return null;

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
      mode: r.mode ?? 'ev_truck',
      customer_order: r.customer_order,
      distance_km: round(r.distance_km, 3),
      drive_minutes: round(r.drive_minutes, 3),
      charging_minutes: round(r.charging_minutes, 3),
      waiting_minutes: round(r.waiting_minutes, 3),
      service_minutes: round(r.service_minutes, 3),
      hold_minutes: round(r.hold_minutes ?? 0, 2),
      finish_minutes: round(r.finish_minutes, 3),
      energy_used_kwh: round(r.energy_used_kwh, 3),
      fuel_liters_used: round(r.fuel_liters_used ?? 0, 3),
      kg_co2: round(r.kg_co2 ?? 0, 3),
      regen_recovered_kwh: round(r.regen_recovered_kwh ?? 0, 3),
      hvac_energy_kwh: round(r.hvac_energy_kwh ?? 0, 3),
      load: round(r.load, 3),
      events: r.events.map((ev) => {
        const out = {
          node_id: ev.node_id,
          kind: ev.kind,
          arrival_min: round(ev.arrival_min, 3),
          departure_min: round(ev.departure_min, 3),
          battery_arrival_kwh: round(ev.battery_arrival_kwh, 3),
          battery_departure_kwh: round(ev.battery_departure_kwh, 3),
          load_after: round(ev.load_after, 3),
          elevation_m: round(ev.elevation_m ?? 0, 1),
        };
        if (ev.fuel_liters_arrival !== null && ev.fuel_liters_arrival !== undefined) {
          out.fuel_liters_arrival = round(ev.fuel_liters_arrival, 3);
          out.fuel_liters_departure = round(ev.fuel_liters_departure, 3);
        }
        if (Number.isFinite(ev.altitude_m)) out.altitude_m = round(ev.altitude_m, 1);
        if (ev.flight_level) out.flight_level = ev.flight_level;
        if (ev.heading_dir) out.heading_dir = ev.heading_dir;
        if (Number.isFinite(ev.bearing_deg)) out.bearing_deg = round(ev.bearing_deg, 1);
        if (ev.hold_minutes && ev.hold_minutes > 0) out.hold_minutes = round(ev.hold_minutes, 2);
        if (ev.sync_role) out.sync_role = ev.sync_role;
        return out;
      }),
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
    engine: 'NOVA Route v2.0.0 / Control Tower + Scenario Builder + Fleet Simulation',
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
  const requestedRouting = config.routing_provider ?? problem.routing_provider ?? 'haversine';

  // Optional real-world road network (OSRM) with deterministic Haversine fallback
  let routingContext = null;
  let routingMeta = {
    routing_provider: 'haversine',
    requested_provider: requestedRouting,
    routing_fallback_used: false,
    routing_fallback_reason: null,
    routing_cache_hit: false,
    routing_polylines: {},
  };

  let routingMs = 0;
  if (requestedRouting === 'osrm') {
    const rStart = Date.now();
    const rRes = await resolveRouting(problem, {
      routing_provider: 'osrm',
      fetchImpl: config.osrmFetchImpl,
      osrmBaseUrl: config.osrmBaseUrl,
      timeoutMs: config.osrmTimeoutMs,
      includeElevation: config.include_elevation === true,
    });
    routingMs = Date.now() - rStart;
    routingContext = createRoutingContext(rRes);
    routingMeta = {
      routing_provider: rRes.provider,
      requested_provider: 'osrm',
      routing_fallback_used: Boolean(rRes.fallback_used),
      routing_fallback_reason: rRes.fallback_reason ?? null,
      routing_cache_hit: Boolean(rRes.cache_hit),
      routing_polylines: rRes.polylines ?? {},
    };
  }
  const solveStartMs = Date.now();

  const rng = createRng(seed);
  const evaluator = new RouteEvaluator(problem, { useTerrain, physicsParams, routingContext });
  const { edges: gnnEdges, scoreMap } = buildEdgeFeaturesAndScores(problem, neuralWeight, physicsParams, routingContext);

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
  let improvementsCount = bestStats.vehiclesUsed > 0 ? 1 : 0;
  let timeLimitHit = false;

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
      improvements_count: improvementsCount,
      elapsed_ms: Date.now() - startMs,
    };
    convergence.push(snap);
    if (onProgress) onProgress({ ...snap, routes_snapshot: routesSnapshot });
  };

  pushSnapshot(0, 'init+2opt');

  for (let it = 1; it <= iterations; it++) {
    if (isCancelled()) break;
    if (maxRuntimeMs !== null && Date.now() - startMs >= maxRuntimeMs) {
      timeLimitHit = true;
      break;
    }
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
      improvementsCount++;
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

    if (it % 25 === 0) await new Promise((r) => setImmediate(r));
    if (it === 1 || it % reportEvery === 0 || it === iterations) {
      pushSnapshot(it, arm.key);
    }
  }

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
        improvementsCount++;
        pushSnapshot(iterDone, 'set_partitioning');
      }
    } else {
      spStatus = 'SKIPPED_SCALE';
    }
  }

  const preAirspaceRoutes = {};
  for (const [vid, r] of bestRoutes.entries()) {
    if (r && r.customer_order.length > 0) preAirspaceRoutes[vid] = r;
  }

  // Synchronize intermodal transshipments & tandem drone-truck rendezvous windows
  const syncReport = applyIntermodalSync(problem, preAirspaceRoutes);

  // Run 3D directional airspace stratification, NFZ & 4D conflict resolution
  const deconflicted = resolveAirspaceConflicts(problem, preAirspaceRoutes);
  const finalRoutesObj = deconflicted.routes;
  const airspaceReport = deconflicted.report;

  // Fetch exact GeoJSON road polylines for solved ground legs when OSRM succeeded
  if (routingMeta.routing_provider === 'osrm' && !routingMeta.routing_fallback_used && config.fetch_polylines !== false) {
    const polys = await fetchSolvedPolylines(problem, finalRoutesObj, {
      fetchImpl: config.osrmFetchImpl,
      osrmBaseUrl: config.osrmBaseUrl,
      timeoutMs: config.osrmTimeoutMs,
    });
    routingMeta.routing_polylines = polys;
  }

  let totalFuelLiters = 0;
  let totalCo2Kg = 0;
  const fleetModes = {};
  for (const r of Object.values(finalRoutesObj)) {
    const m = r.mode ?? 'ev_truck';
    fleetModes[m] = (fleetModes[m] ?? 0) + 1;
    totalFuelLiters += r.fuel_liters_used ?? 0;
    totalCo2Kg += r.kg_co2 ?? 0;
  }

  const solveMs = Date.now() - solveStartMs;
  const runtimeSec = (Date.now() - startMs) / 1000;
  const initialStatus = bestUnassigned.length === 0
    ? 'FEASIBLE'
    : (problem.customers.length > 0 && bestUnassigned.length === problem.customers.length ? 'INFEASIBLE' : 'PARTIAL');
  const rawResult = {
    status: initialStatus,
    objective_km_equivalent: bestStats.objective,
    total_distance_km: bestStats.distance,
    vehicles_used: bestStats.vehiclesUsed,
    routes: finalRoutesObj,
    unassigned_customers: bestUnassigned,
    iterations: iterDone,
    runtime_seconds: runtimeSec,
    metadata: {
      engine_version: '2.0.0',
      seed,
      optimality_proven: false,
      improvements_count: improvementsCount,
      time_limit_hit: timeLimitHit,
      max_runtime_ms: maxRuntimeMs,
      routing_ms: routingMs,
      solve_ms: solveMs,
      gnn_backend: 'physics-gnn-10feat',
      neural_weight: neuralWeight,
      bandit_mode: banditMode,
      bandit_priors_loaded: useBanditPriors,
      acceptance,
      use_terrain: useTerrain,
      longitudinal_physics: physicsParams !== null,
      coord_mode: problem.coord_mode ?? 'planar',
      ...routingMeta,
      ambient_temp_c: physicsParams ? physicsParams.ambient_temp_c : null,
      wind_headwind_kmh: physicsParams ? physicsParams.wind_headwind_kmh : null,
      usable_battery_frac: round(evaluator.usableBatteryFrac, 4),
      risk_aversion: useParetoGuidance ? riskAversion : null,
      cvar_90: riskSummary ? riskSummary.cvar_90 : null,
      risk_summary: riskSummary,
      fleet_modes: fleetModes,
      total_fuel_liters: round(totalFuelLiters, 2),
      total_co2_kg: round(totalCo2Kg, 2),
      airspace_conflicts_resolved: airspaceReport.conflicts_resolved,
      airspace_report: airspaceReport,
      intermodal_handoffs: syncReport.handoffs,
      tandem_sync_events: syncReport.tandem_events,
      accel_backend: 'nodejs-js-bound-cache',
      set_partitioning_status: spStatus,
      route_pool_size: spPoolSize,
      dual_bound_km_equivalent: round(Math.min(dualBound, bestStats.objective || dualBound), 3),
      convergence,
      operator_stats: bandit.summary(),
      gnn_edges: gnnEdges,
    },
  };
  const audit = auditSolution(problem, rawResult, { useTerrain, physicsParams, routingContext });
  // Honest status: NEVER claim FEASIBLE if audit fails or customers are unassigned
  const honestStatus = (!audit.feasible || (problem.customers.length > 0 && bestUnassigned.length === problem.customers.length))
    ? 'INFEASIBLE'
    : (bestUnassigned.length === 0 ? 'FEASIBLE' : 'PARTIAL');
  rawResult.status = honestStatus;
  const formatted = formatResult(rawResult);
  formatted.status = honestStatus;
  formatted.audit_valid = audit.feasible;
  formatted.audit_violations = audit.violations;
  formatted.audit = audit;
  return { rawResult, formatted };
}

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

  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => Math.abs(c[b]) - Math.abs(c[a]));
  const sufBest = new Float64Array(n + 1);
  for (let d = n - 1; d >= 0; d--) {
    const idx = order[d];
    const contrib = isMax ? Math.max(0, c[idx]) : Math.min(0, c[idx]);
    sufBest[d] = sufBest[d + 1] + contrib;
  }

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
