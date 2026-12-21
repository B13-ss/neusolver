/**
 * NeuSolver v1.1.0 (NOVA Route) — Independent First-Principles Physics,
 * Airspace, Intermodal Transshipment & Tandem Drone-Truck Auditor.
 * Zero shared cache with the solver.
 */

import { usableBatteryFraction } from '../../physics.js';
import {
  getEffectiveBatteryKwh,
  headingDirection,
  isAerialMode,
  isFuelMode,
  isStationCompatible,
  round,
  vehicleCanServeCustomer,
} from './models.js';
import {
  computeArcPhysics,
  stationRefillDurationMinutes,
} from './physics.js';
import {
  FLIGHT_LEVELS,
  detectAirspaceConflicts,
  detectNoFlyViolations,
} from './airspace.js';

function findEventAtNode(route, nodeId, preferredKinds = null) {
  const evs = route?.events ?? [];
  if (preferredKinds) {
    const match = evs.find((e) => e.node_id === nodeId && preferredKinds.includes(e.kind));
    if (match) return match;
  }
  return evs.find((e) => e.node_id === nodeId) ?? null;
}

export function auditSolution(
  problem,
  result,
  { tol = 1e-4, useTerrain = true, physicsParams = null, routingContext = null } = {},
) {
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
  let totalFuel = 0;
  let totalCo2 = 0;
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

    const mode = vehicle.mode ?? 'ev_truck';
    const aerial = isAerialMode(mode);
    const fuelMode = isFuelMode(mode);

    if (!Number.isFinite(r.distance_km) || !Number.isFinite(r.energy_used_kwh)) {
      violations.push(`[${vid}] non-finite reported route distance or energy`);
      continue;
    }

    const effBatt = getEffectiveBatteryKwh(vehicle, effPhysics);
    if (fuelMode && Math.abs(effBatt - vehicle.battery_kwh) > tol) {
      violations.push(`[${vid}] fuel-powered mode must not apply cold-battery derating`);
    }
    if (new Set(r.customer_order).size !== r.customer_order.length) {
      violations.push(`[${vid}] duplicate customer inside customer_order`);
    }
    for (const cid of r.customer_order) {
      const c = nodeMap.get(cid);
      if (c && !vehicleCanServeCustomer(vehicle, c)) {
        violations.push(`[${vid}] mode ${mode} cannot serve incompatible customer ${cid}`);
      }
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
      violations.push(
        fuelMode
          ? `[${vid}] initial fuel exceeds tank capacity at ${prevEv.node_id}`
          : `[${vid}] initial battery exceeds cold-derated capacity at ${prevEv.node_id}`,
      );
    }

    let delivered = 0;
    let remaining = totalLoad;
    let calcDist = 0;
    let calcEnergy = 0;
    let calcFuel = 0;
    let calcCo2 = 0;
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
        routingContext,
      );
      calcDist += leg.km;
      calcEnergy += leg.kwh;
      calcFuel += leg.fuelLiters ?? 0;
      calcCo2 += leg.co2Kg ?? 0;
      calcRegen += leg.regenKwh;
      calcHvac += leg.hvacKwh ?? 0;

      if (leg.grounded) {
        violations.push(`[${vid}] drone flew during unsafe storm (${leg.stormSeverity.toFixed(2)}) ${prevEv.node_id}->${ev.node_id}`);
      } else if (leg.blocked) {
        violations.push(`[${vid}] blocked corridor / range limit violated ${prevEv.node_id}->${ev.node_id}`);
      }
      if (aerial && Number.isFinite(ev.altitude_m)) {
        const expectedDir = headingDirection(leg.bearingDeg);
        const spec = FLIGHT_LEVELS[mode];
        if (spec && !spec[expectedDir].some((z) => Math.abs(z - ev.altitude_m) < 1.0)) {
          violations.push(`[${vid}] directional flight-level violation on ${prevEv.node_id}->${ev.node_id} (${expectedDir}, ${ev.altitude_m}m)`);
        }
      }
      if (Math.abs((prevEv.departure_min + leg.travelMin) - ev.arrival_min) > 1e-2) {
        violations.push(`[${vid}] travel-time continuity error ${prevEv.node_id}->${ev.node_id}`);
      }
      if (Math.abs((prevEv.battery_departure_kwh - leg.kwh) - ev.battery_arrival_kwh) > 1e-2) {
        violations.push(`[${vid}] energy/fuel conservation error ${prevEv.node_id}->${ev.node_id}`);
      }
      if (ev.battery_arrival_kwh < vehicle.reserve_kwh - tol) {
        violations.push(`[${vid}] energy/fuel below reserve at ${ev.node_id}`);
      }
      if (ev.battery_departure_kwh > effBatt + tol) {
        violations.push(
          fuelMode
            ? `[${vid}] fuel tank exceeded capacity at ${ev.node_id} (cap ${effBatt.toFixed(2)})`
            : `[${vid}] battery overcharged beyond cold-derated capacity at ${ev.node_id} (cap ${effBatt.toFixed(2)})`,
        );
      }
      if (ev.kind === 'customer') {
        visited.push(ev.node_id);
        if (ev.arrival_min > node.due_time + tol) {
          violations.push(`[${vid}] time window violated at ${ev.node_id}`);
        }
        delivered += node.demand;
        remaining = Math.max(0, remaining - node.demand);
      } else if (['charge', 'refuel', 'airport_stop', 'battery_swap', 'transfer_hub'].includes(ev.kind)) {
        if (ev.kind !== 'transfer_hub') chargingStops++;
        if (disabledSet.has(ev.node_id)) {
          violations.push(`[${vid}] disabled station/hub used: ${ev.node_id}`);
        }
        if (!isStationCompatible(vehicle, node)) {
          violations.push(`[${vid}] incompatible station/hub ${ev.node_id} (${node.kind}) for ${mode}`);
        }
        const expectedDur = stationRefillDurationMinutes(vehicle, node, ev.battery_arrival_kwh, ev.battery_departure_kwh);
        const holdOnEv = ev.hold_minutes ?? 0;
        if (Math.abs(((ev.departure_min - holdOnEv) - ev.arrival_min) - expectedDur) > 1e-2) {
          violations.push(`[${vid}] refill/charge/turnaround duration mismatch at ${ev.node_id}`);
        }
      } else if ((ev.kind === 'depot_return' || ev.kind === 'hub_return') && ev.arrival_min > vehicle.max_route_minutes + tol) {
        violations.push(`[${vid}] max_route_minutes exceeded`);
      }
      prevEv = ev;
      prevNode = node;
    }

    if (JSON.stringify(visited) !== JSON.stringify(r.customer_order)) {
      violations.push(`[${vid}] customer sequence mismatch`);
    }
    if (Math.abs(calcDist - r.distance_km) > 1e-2) {
      violations.push(`[${vid}] distance mismatch`);
    }
    if (Math.abs(calcEnergy - r.energy_used_kwh) > 1e-2) {
      violations.push(`[${vid}] energy/fuel mismatch`);
    }
    seen.push(...r.customer_order);
    totalDist += calcDist;
    totalEnergy += calcEnergy;
    totalFuel += calcFuel;
    totalCo2 += calcCo2;
    totalRegen += calcRegen;
    totalHvac += calcHvac;
  }

  // Independent 4D spatiotemporal airspace separation & no-fly zone checks
  const airspaceConflicts = detectAirspaceConflicts(problem, result.routes ?? {});
  for (const cf of airspaceConflicts) {
    violations.push(
      `[airspace] separation breach ${cf.vehicle_a} (${cf.leg_a} @ ${cf.flight_level_a}) vs ${cf.vehicle_b} (${cf.leg_b} @ ${cf.flight_level_b}): ${cf.min_horizontal_km}km < ${cf.required_horizontal_km}km (dz=${cf.vertical_diff_m}m)`,
    );
  }
  const noFlyBreaches = detectNoFlyViolations(problem, result.routes ?? {});
  for (const nfb of noFlyBreaches) {
    violations.push(
      `[airspace] no-fly zone breach ${nfb.vehicle_id} (${nfb.leg} @ ${nfb.flight_level}) entered ${nfb.zone_id} (${nfb.min_distance_km}km < ${nfb.radius_km}km)`,
    );
  }

  // Independent intermodal transshipment precedence & tandem drone-truck sync checks
  const links = problem.intermodal_links ?? [];
  let intermodalChecked = 0;
  let tandemChecked = 0;
  for (const lk of links) {
    if (lk.type === 'transfer') {
      const inRoute = result.routes?.[lk.inbound_vehicle_id];
      const outRoute = result.routes?.[lk.outbound_vehicle_id];
      if (!inRoute || !outRoute || !inRoute.customer_order?.length || !outRoute.customer_order?.length) continue;
      intermodalChecked++;
      const inEv = findEventAtNode(inRoute, lk.inbound_node_id, ['customer', 'airport_stop', 'transfer_hub', 'depot_return', 'hub_return']);
      const outEv = findEventAtNode(outRoute, lk.outbound_node_id, ['depot', 'hub_start', 'transfer_hub', 'customer']);
      if (!inEv) {
        violations.push(`[intermodal] ${lk.id}: inbound vehicle ${lk.inbound_vehicle_id} never reached handoff node ${lk.inbound_node_id}`);
        continue;
      }
      if (!outEv) {
        violations.push(`[intermodal] ${lk.id}: outbound vehicle ${lk.outbound_vehicle_id} never visited handoff node ${lk.outbound_node_id}`);
        continue;
      }
      const minDep = inEv.arrival_min + lk.transfer_minutes;
      if (outEv.departure_min + tol < minDep) {
        violations.push(
          `[intermodal] ${lk.id}: ${lk.outbound_vehicle_id} departed ${lk.outbound_node_id} at ${outEv.departure_min.toFixed(1)}m before ${lk.inbound_vehicle_id} arrival+transfer (${inEv.arrival_min.toFixed(1)}+${lk.transfer_minutes}=${minDep.toFixed(1)}m)`,
        );
      }
    } else if (lk.type === 'tandem_drone') {
      const carrierRoute = result.routes?.[lk.carrier_vehicle_id];
      const droneRoute = result.routes?.[lk.drone_vehicle_id];
      if (!carrierRoute || !droneRoute || !carrierRoute.customer_order?.length || !droneRoute.customer_order?.length) continue;
      tandemChecked++;
      const launchEvCarrier = findEventAtNode(carrierRoute, lk.launch_node_id);
      const launchEvDrone = droneRoute.events?.[0];
      const recoverEvCarrier = findEventAtNode(carrierRoute, lk.recover_node_id);
      const recoverEvDrone = droneRoute.events?.[droneRoute.events.length - 1];

      if (!launchEvCarrier || !recoverEvCarrier) {
        violations.push(`[tandem] ${lk.id}: carrier ${lk.carrier_vehicle_id} missing rendezvous node ${lk.launch_node_id}/${lk.recover_node_id}`);
        continue;
      }
      if (!launchEvDrone || launchEvDrone.node_id !== lk.launch_node_id) {
        violations.push(`[tandem] ${lk.id}: drone ${lk.drone_vehicle_id} must launch from carrier node ${lk.launch_node_id}`);
        continue;
      }
      if (!recoverEvDrone || recoverEvDrone.node_id !== lk.recover_node_id) {
        violations.push(`[tandem] ${lk.id}: drone ${lk.drone_vehicle_id} must recover at carrier node ${lk.recover_node_id}`);
        continue;
      }
      const minLaunch = launchEvCarrier.arrival_min + lk.launch_buffer_minutes;
      if (launchEvDrone.departure_min + tol < minLaunch) {
        violations.push(
          `[tandem] ${lk.id}: drone ${lk.drone_vehicle_id} launched at ${launchEvDrone.departure_min.toFixed(1)}m before carrier ${lk.carrier_vehicle_id} rendezvous (${minLaunch.toFixed(1)}m)`,
        );
      }
      if (recoverEvCarrier.departure_min + tol < recoverEvDrone.arrival_min) {
        violations.push(
          `[tandem] ${lk.id}: carrier ${lk.carrier_vehicle_id} departed ${lk.recover_node_id} at ${recoverEvCarrier.departure_min.toFixed(1)}m before drone recovery (${recoverEvDrone.arrival_min.toFixed(1)}m)`,
        );
      }
    }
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
    recomputed_fuel_liters: round(totalFuel, 3),
    recomputed_co2_kg: round(totalCo2, 3),
    regen_recovered_kwh: round(totalRegen, 3),
    hvac_energy_kwh: round(totalHvac, 3),
    usable_battery_frac: round(usableFrac, 4),
    longitudinal_physics: effPhysics !== null,
    charging_stops: chargingStops,
    airspace_conflicts: airspaceConflicts.length,
    airspace_conflict_details: airspaceConflicts,
    no_fly_violations: noFlyBreaches.length,
    intermodal_links_checked: intermodalChecked,
    tandem_links_checked: tandemChecked,
    routing_provider: routingContext?.provider ?? 'haversine',
    vehicles_checked: Object.keys(result.routes ?? {}).length,
    customers_served: seen.length,
  };
}
