import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';

import {
  DEFAULT_PHYSICS_PARAMS,
  ParetoLabelSettingRouter,
  StormScenarioGenerator,
  TimeDependentTravelTimeModel,
  airDensityKgM3,
  computeLongitudinalArcPhysics,
  computePhysicsEdgeMatrices,
  corneringSpeedCapKmph,
  cvarEdgeRisk,
  finiteMatrixToJson,
  haversineKm,
  neuralEnsembleUncertainty,
  rollingResistanceCoeff,
  usableBatteryFraction,
} from '../physics.js';

import {
  auditSolution,
  bearingDeg,
  clearRoutingCache,
  computeArcPhysics,
  detectAirspaceConflicts,
  detectNoFlyViolations,
  flightLevelForBearing,
  getEffectiveBatteryKwh,
  getPresetScenarios,
  headingDirection,
  makeEurasiaCorridorInstance,
  makeIntermodalTandemInstance,
  problemFromDict,
  resolveAirspaceConflicts,
  resolvePhysicsParams,
  resolveRouting,
  solveEvrp,
  solveMilp,
} from '../evrp.js';

import { app } from '../server.js';

test('ISA air density, rolling resistance, cornering cap, and cold derating', () => {
  const rhoSea = airDensityKgM3(0, 20);
  const rhoAlps = airDensityKgM3(2000, 20);
  const rhoHot = airDensityKgM3(0, 40);
  assert.ok(rhoAlps < rhoSea, 'air density must drop with altitude');
  assert.ok(rhoHot < rhoSea, 'air density must drop with temperature');

  assert.ok(rollingResistanceCoeff(90, 0.006, 0.00012) > rollingResistanceCoeff(30, 0.006, 0.00012));
  assert.ok(rollingResistanceCoeff(1000, 0.006, 0.00012) <= 0.05);

  const capFlat = corneringSpeedCapKmph(0, 0.85, 0);
  const capCurve = corneringSpeedCapKmph(5, 0.85, 0);
  const capStorm = corneringSpeedCapKmph(5, 0.85, 0.8);
  assert.equal(capFlat, Infinity);
  assert.ok(Number.isFinite(capCurve) && capStorm < capCurve);

  assert.equal(usableBatteryFraction(20), 1.0);
  assert.equal(usableBatteryFraction(5), 1.0);
  assert.ok(Math.abs(usableBatteryFraction(-15) - 0.8) < 1e-9);
  assert.equal(usableBatteryFraction(-80), 0.5);
});

test('longitudinal arc physics: headwind, slope, regen SOC taper, and HVAC load', () => {
  const base = { distKm: 10, baseSpeedKmph: 80, elevFromM: 500, elevToM: 500, params: DEFAULT_PHYSICS_PARAMS, soc: 0.7 };
  const calm = computeLongitudinalArcPhysics(base);
  const headwind = computeLongitudinalArcPhysics({
    ...base,
    params: { ...DEFAULT_PHYSICS_PARAMS, wind_headwind_kmh: 35 },
  });
  assert.ok(headwind.energy_kwh > calm.energy_kwh, 'headwind must increase energy');

  const uphill = computeLongitudinalArcPhysics({ ...base, elevToM: 1000 });
  const downhillLowSoc = computeLongitudinalArcPhysics({ ...base, elevFromM: 1000, elevToM: 500, soc: 0.5 });
  const downhillFullSoc = computeLongitudinalArcPhysics({ ...base, elevFromM: 1000, elevToM: 500, soc: 0.99 });
  assert.ok(uphill.energy_kwh > calm.energy_kwh, 'uphill must consume more energy than flat');
  assert.ok(downhillLowSoc.regen_kwh > 0, 'steep downhill at 50% SOC must recover regen');
  assert.equal(downhillFullSoc.regen_kwh, 0, 'near-full SOC must taper regen to 0');

  const cold = computeLongitudinalArcPhysics({
    ...base,
    params: { ...DEFAULT_PHYSICS_PARAMS, ambient_temp_c: -10 },
  });
  const mild = computeLongitudinalArcPhysics({
    ...base,
    params: { ...DEFAULT_PHYSICS_PARAMS, ambient_temp_c: 21 },
  });
  assert.ok(cold.hvac_kwh > mild.hvac_kwh, 'cold weather must increase HVAC draw');
});

test('TimeDependentTravelTimeModel FIFO verification', () => {
  const smooth = new TimeDependentTravelTimeModel([
    [0, 75],
    [480, 45],
    [720, 70],
    [1440, 75],
  ]);
  assert.equal(smooth.verifyFifo(20, 240), true);

  // Sharp acceleration jump (10 -> 120 km/h in 2 min) lets later departures overtake earlier ones (non-FIFO)
  const nonFifo = new TimeDependentTravelTimeModel([
    [0, 10],
    [300, 10],
    [302, 120],
    [1440, 120],
  ]);
  assert.equal(nonFifo.verifyFifo(30, 360), false);
});

test('finiteMatrixToJson eliminates Infinity and NaN safely', () => {
  const out = finiteMatrixToJson([[0, Infinity, -Infinity, NaN, 1.2345678]], 3);
  assert.deepEqual(out, [[0, null, null, null, 1.235]]);
  assert.doesNotThrow(() => JSON.stringify(out));
});

test('neuralEnsembleUncertainty avoids probability inversion on blocked/zero arcs', () => {
  const p = [
    [0, 0.8, 0.0, 0.3],
    [0.8, 0, 0.4, 0.0],
    [0.0, 0.4, 0, 0.7],
    [0.3, 0.0, 0.7, 0],
  ];
  const blocked = [
    [true, false, true, false],
    [false, true, false, false],
    [true, false, true, false],
    [false, false, false, true],
  ];
  const { mean, std } = neuralEnsembleUncertainty(p, blocked, { nMembers: 16, dropout: 0.2, seed: 42 });
  assert.equal(mean[0][2], 0);
  assert.equal(std[0][2], 0);
  assert.equal(mean[1][3], 0);
  assert.equal(std[1][3], 0);
  assert.equal(mean[0][0], 0);
  assert.ok(mean[0][1] > 0.5 && mean[0][1] < 1.0);
  assert.ok(std[0][1] > 0);
});

test('ParetoLabelSettingRouter dominance, routeAll parity, and CVaR', () => {
  const time = [
    [0, 10, 25, 100],
    [10, 0, 10, 20],
    [25, 10, 0, 5],
    [100, 20, 5, 0],
  ];
  const energy = [
    [0, 2, 1, 10],
    [2, 0, 2, 5],
    [1, 2, 0, 1],
    [10, 5, 1, 0],
  ];
  const risk = [
    [0, 0.1, 0.6, 0.9],
    [0.1, 0, 0.1, 0.1],
    [0.6, 0.1, 0, 0.2],
    [0.9, 0.1, 0.2, 0],
  ];
  const blocked = Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (__, j) => i === j));
  const router = new ParetoLabelSettingRouter(time, energy, risk, blocked, 8);
  const all = router.routeAll(0);
  const single = router.route(0, 3);
  assert.ok(single.length >= 1);
  assert.equal(all[3].length, single.length);
  assert.deepEqual(all[3][0].nodes, single[0].nodes);

  // Exact CVaR_0.9 over [0..9] selects top 10% (9)
  assert.equal(cvarEdgeRisk([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 0.9), 9);
});

test('StormScenarioGenerator bounds, determinism, and Wasserstein-1 weights', () => {
  const g1 = new StormScenarioGenerator(3, { seed: 99 });
  const g2 = new StormScenarioGenerator(3, { seed: 99 });
  const s1 = g1.simulate([0.2, 0.5, 0.9], { horizonMin: 180, dtMin: 30, nScenarios: 24 });
  const s2 = g2.simulate([0.2, 0.5, 0.9], { horizonMin: 180, dtMin: 30, nScenarios: 24 });
  assert.deepEqual(s1, s2);
  for (const sc of s1) {
    for (const step of sc) {
      for (const v of step) {
        assert.ok(v >= 0 && v <= 1, `OU value out of [0,1]: ${v}`);
      }
    }
  }
  const reduced = StormScenarioGenerator.wassersteinReduce(s1, 4);
  assert.equal(reduced.scenarios.length, 4);
  const wSum = reduced.weights.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(wSum - 1.0) < 1e-9, `W1 weights must sum to 1, got ${wSum}`);
});

test('Haversine distance accuracy (Munich to Garmisch-Partenkirchen)', () => {
  const km = haversineKm(48.1351, 11.5820, 47.4917, 11.0955);
  assert.ok(km > 76 && km < 85, `Expected ~80 km, got ${km}`);
});

test('all presets solve cleanly and pass independent physics auditor', async () => {
  const presets = getPresetScenarios();
  for (const id of ['bavaria_alps_geo', 'carpathians_corridor_geo', 'demo_6', 'schneider_c20', 'alpine_terrain_24', 'schneider_r25']) {
    const preset = presets[id];
    const { formatted } = await solveEvrp(preset.problem, {
      iterations: 60,
      seed: 2026,
      use_pareto_guidance: id.endsWith('_geo'),
    });
    assert.equal(formatted.audit_valid, true, `Preset ${id} failed audit: ${formatted.audit_violations.join('; ')}`);
    assert.equal(formatted.audit.violations.length, 0);
  }
});

test('independent auditor detects tampered blocked edge, disabled charger, cold overcharge, and NaN', async () => {
  const presets = getPresetScenarios();
  const bav = presets.bavaria_alps_geo.problem;
  const physicsParams = resolvePhysicsParams(bav);
  const { rawResult } = await solveEvrp(bav, { iterations: 40, seed: 2026 });
  const ok = auditSolution(bav, rawResult, { physicsParams });
  assert.equal(ok.feasible, true);

  // 1. Tamper: overcharge beyond cold-derated effective cap
  const overcharged = structuredClone(rawResult);
  const firstVid = Object.keys(overcharged.routes)[0];
  overcharged.routes[firstVid].events[0].battery_departure_kwh = bav.vehicles[0].battery_kwh; // exceeds -4°C derate (91%)
  const repOver = auditSolution(bav, overcharged, { physicsParams });
  assert.equal(repOver.feasible, false);
  assert.ok(repOver.violations.some((v) => v.includes('cold-derated') || v.includes('overcharged')));

  // 2. Tamper: NaN reported metric
  const nanRes = structuredClone(rawResult);
  nanRes.routes[firstVid].distance_km = NaN;
  const repNan = auditSolution(bav, nanRes, { physicsParams });
  assert.equal(repNan.feasible, false);
  assert.ok(repNan.violations.some((v) => v.includes('non-finite')));

  // 3. Tamper: disable a station that a solved route used
  const carp = presets.carpathians_corridor_geo.problem;
  const disabledCheck = auditSolution(
    problemFromDict({ ...carp, hazards: { ...carp.hazards, disabled_stations: ['S_COM'] } }),
    rawResult,
    { physicsParams },
  );
  assert.equal(disabledCheck.feasible, false);

  // 4. Tamper: blocked edge check directly in physics matrices
  const mats = computePhysicsEdgeMatrices({
    distKm: [[0, 10], [10, 0]],
    blockedEdges: [[0, 1]],
  });
  assert.equal(mats.blocked_mask[0][1], true);
  assert.equal(mats.energy_kwh[0][1], Infinity);
  assert.equal(finiteMatrixToJson(mats.energy_kwh)[0][1], null);
});

test('live Express HTTP API endpoints (/health, /v1/terrain_physics, /v1/neuro_guidance, /v1/solve_evrp, /v1/jobs)', async () => {
  const srv = http.createServer(app);
  await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const { port } = srv.address();
  const base = `http://127.0.0.1:${port}`;

  try {
    // Health
    const health = await (await fetch(`${base}/health`)).json();
    assert.equal(health.status, 'ok');
    assert.equal(health.version, '1.1.0');
    assert.ok(health.features.includes('terrain_physics'));
    assert.ok(health.features.includes('neuro_guidance'));
    assert.ok(health.features.includes('multimodal_fleet'));
    assert.ok(health.features.includes('airspace_deconfliction_4d'));
    assert.ok(health.features.includes('modular_engine'));
    assert.ok(health.features.includes('intermodal_transshipment'));
    assert.ok(health.features.includes('tandem_drone_sync'));
    assert.ok(health.features.includes('osrm_routing_adapter'));

    // Presets
    const presetsResp = await (await fetch(`${base}/v1/presets`)).json();
    assert.ok(presetsResp.presets.some((p) => p.id === 'eurasia_corridor'));
    assert.ok(presetsResp.presets.some((p) => p.id === 'intermodal_tandem_eu'));
    assert.ok(presetsResp.presets.some((p) => p.id === 'bavaria_alps_geo'));
    assert.ok(presetsResp.presets.some((p) => p.id === 'carpathians_corridor_geo'));

    // Demo NaN query param safety
    const demoResp = await fetch(`${base}/v1/demo?n_customers=notanumber&iterations=NaN`);
    assert.equal(demoResp.status, 200);
    const demo = await demoResp.json();
    assert.equal(demo.audit_valid, true);

    // /v1/terrain_physics valid + blocked_edges JSON safety
    const tpResp = await fetch(`${base}/v1/terrain_physics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        dist_km: [[0, 14, 22], [14, 0, 11], [22, 11, 0]],
        base_speed_kmph: 75,
        elev_m: [519, 708, 913],
        ambient_temp_c: -4,
        wind_headwind_kmh: 18,
        storm_zones: [[0, 1, 0.5]],
        blocked_edges: [[0, 2]],
        speed_profile: [[0, 75], [480, 45], [720, 70], [1440, 75]],
      }),
    });
    assert.equal(tpResp.status, 200);
    const tp = await tpResp.json();
    assert.equal(tp.blocked_mask[0][2], true);
    assert.equal(tp.energy_kwh[0][2], null);
    assert.equal(tp.time_min[0][2], null);
    assert.equal(tp.fifo_ok, true);
    assert.ok(tp.usable_battery_frac < 1.0);

    // /v1/terrain_physics validation error -> 422
    const badTp = await fetch(`${base}/v1/terrain_physics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dist_km: [[0, 1]] }),
    });
    assert.equal(badTp.status, 422);

    // /v1/neuro_guidance on real-geo preset
    const bav = presetsResp.presets.find((p) => p.id === 'bavaria_alps_geo').problem;
    const ngResp = await fetch(`${base}/v1/neuro_guidance`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ problem: bav, ambient_temp_c: -4, wind_headwind_kmh: 18, risk_aversion: 0.6 }),
    });
    assert.equal(ngResp.status, 200);
    const ng = await ngResp.json();
    assert.ok(ng.cvar_90 >= 0 && ng.cvar_90 <= 1);
    assert.ok(ng.usable_battery_frac < 1.0);
    assert.ok(Math.abs(ng.scenario_weights.reduce((a, b) => a + b, 0) - 1) < 1e-3);
    assert.ok(Object.keys(ng.pareto_advice).length > 0);

    // /v1/solve_milp
    const milp = solveMilp({ objective: [3, 2], sense: 'max', constraints: [{ coeffs: [2, 1], sense: '<=', rhs: 2 }] });
    assert.equal(milp.status, 'OPTIMAL');
    assert.equal(milp.objective, 3);

    // /v1/solve_evrp + /v1/audit parity
    const evrpResp = await fetch(`${base}/v1/solve_evrp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        problem: bav,
        iterations: 40,
        use_longitudinal_physics: true,
        use_pareto_guidance: true,
        ambient_temp_c: -4,
        wind_headwind_kmh: 18,
      }),
    });
    assert.equal(evrpResp.status, 200);
    const evrpRes = await evrpResp.json();
    assert.equal(evrpRes.audit_valid, true);

    const auditResp = await fetch(`${base}/v1/audit`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ problem: bav, result: evrpRes, use_longitudinal_physics: true, ambient_temp_c: -4, wind_headwind_kmh: 18 }),
    });
    const auditData = await auditResp.json();
    assert.equal(auditData.feasible, true);

    // Async job lifecycle
    const jobStart = await (await fetch(`${base}/v1/solve_evrp/async`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ problem: bav, iterations: 120 }),
    })).json();
    assert.ok(jobStart.job_id);
    const jobPoll = await (await fetch(`${base}/v1/jobs/${jobStart.job_id}`)).json();
    assert.ok(['RUNNING', 'COMPLETED', 'CANCELLING', 'CANCELLED'].includes(jobPoll.status));
    await fetch(`${base}/v1/jobs/${jobStart.job_id}/cancel`, { method: 'POST' });

    // /v1/airspace/check on Eurasia corridor
    const eurasia = presetsResp.presets.find((p) => p.id === 'eurasia_corridor').problem;
    const eurSolve = await (await fetch(`${base}/v1/solve_evrp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ problem: eurasia, iterations: 60 }),
    })).json();
    assert.equal(eurSolve.status, 'FEASIBLE');
    assert.equal(eurSolve.audit_valid, true);
    const airCheck = await (await fetch(`${base}/v1/airspace/check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ problem: eurasia, routes: eurSolve.routes, resolve: false }),
    })).json();
    assert.equal(airCheck.airspace_safe, true);
    assert.equal(airCheck.remaining_conflicts, 0);
  } finally {
    await new Promise((resolve) => srv.close(resolve));
  }
});

test('ICE truck fuel physics: load/grade scaling, CO2 tracking, and zero cold-battery derating', () => {
  const coldParams = { ...DEFAULT_PHYSICS_PARAMS, ambient_temp_c: -18 };
  const prob = problemFromDict({
    depot: { id: 'D', x: 0, y: 0, kind: 'depot', elevation_m: 100 },
    customers: [{ id: 'C', x: 100, y: 0, kind: 'customer', demand: 40, elevation_m: 1100 }],
    stations: [{ id: 'F', x: 50, y: 0, kind: 'fuel_station', refuel_rate_lpm: 90 }],
    vehicles: [{
      id: 'ICE_1',
      mode: 'ice_truck',
      capacity: 100,
      fuel_liters: 500,
      initial_fuel_liters: 500,
      reserve_fuel_liters: 50,
      fuel_l_per_100km: 30,
      refuel_rate_lpm: 90,
      co2_kg_per_liter: 2.68,
      speed_kmph: 80,
    }],
    road_factor: 1.0,
    physics_params: coldParams,
  });
  const ice = prob.vehicles[0];
  assert.equal(getEffectiveBatteryKwh(ice, coldParams), 500, 'ICE truck must have zero cold-battery derating');

  const flatEnd = { id: 'C_FLAT', x: 100, y: 0, elevation_m: 100 };
  const uphill = computeArcPhysics(prob.depot, prob.customers[0], 80, ice, 1.0, null, true, coldParams);
  const flatLoaded = computeArcPhysics(prob.depot, flatEnd, 80, ice, 1.0, null, true, coldParams);
  const flatEmpty = computeArcPhysics(prob.depot, flatEnd, 0, ice, 1.0, null, true, coldParams);

  assert.ok(uphill.fuelLiters > flatLoaded.fuelLiters, 'uphill grade must increase diesel burn');
  assert.ok(flatLoaded.fuelLiters > flatEmpty.fuelLiters, 'heavier payload must increase diesel burn');
  assert.ok(Math.abs(uphill.co2Kg - uphill.fuelLiters * 2.68) < 1e-6, 'CO2 must equal fuelLiters * 2.68');
  assert.equal(uphill.regenKwh, 0, 'ICE truck must not claim regenerative braking');
});

test('cargo plane jet-stream wind projection, airport-only constraint, and Jet-A1 burn', () => {
  const muc = { id: 'MUC', lat: 48.3537, lon: 11.775, elevation_m: 453 };
  const pvg = { id: 'PVG', lat: 31.1443, lon: 121.8083, elevation_m: 4 };
  const prob = problemFromDict({
    depot: { id: 'D', lat: 48.3537, lon: 11.775, kind: 'depot' },
    customers: [{ id: 'C_STREET', lat: 48.4, lon: 11.8, kind: 'customer', demand: 5 }],
    stations: [],
    vehicles: [{
      id: 'AIR_1',
      mode: 'cargo_plane',
      capacity: 50,
      fuel_liters: 60000,
      cruise_speed_kmph: 820,
      jet_fuel_l_per_km: 3.1,
      jet_stream_kmh: 70,
      max_range_km: 9500,
    }],
  });
  const jet = prob.vehicles[0];
  const east = computeArcPhysics(muc, pvg, 30, jet, 1.16, null, true, null);
  const west = computeArcPhysics(pvg, muc, 30, jet, 1.16, null, true, null);

  assert.ok(east.effectiveSpeedKmph > west.effectiveSpeedKmph, 'eastbound jet stream tailwind must beat westbound headwind');
  assert.ok(east.travelMin < west.travelMin, 'eastbound flight time must be shorter than westbound');
  assert.ok(east.fuelLiters > 0 && east.co2Kg > 0);
  // Great-circle distance ignores road_factor
  assert.ok(Math.abs(east.km - haversineKm(muc.lat, muc.lon, pvg.lat, pvg.lon)) < 1e-3);
  assert.equal(headingDirection(bearingDeg(muc, pvg)), 'east');
  assert.equal(headingDirection(bearingDeg(pvg, muc)), 'west');
  assert.ok(flightLevelForBearing(bearingDeg(muc, pvg), 'cargo_plane', 0) === 9450); // FL310 odd
  assert.ok(flightLevelForBearing(bearingDeg(pvg, muc), 'cargo_plane', 0) === 9140); // FL300 even
});

test('drone wind-gust grounding when storm_severity > 0.55 and range limit', () => {
  const hub = { id: 'HUB', x: 0, y: 0, kind: 'depot' };
  const close = { id: 'C1', x: 8, y: 0, kind: 'customer', demand: 2 };
  const far = { id: 'C2', x: 60, y: 0, kind: 'customer', demand: 2 };
  const prob = problemFromDict({
    depot: hub,
    customers: [close, far],
    stations: [],
    vehicles: [{ id: 'DRN_1', mode: 'drone', capacity: 5, max_range_km: 30, max_wind_severity: 0.55 }],
    hazards: { zones: [{ id: 'GUST', x: 4, y: 0, radius: 3, speed_mult: 0.38, energy_mult: 1.4 }] }, // severity 0.62 > 0.55
  });
  const drn = prob.vehicles[0];
  const calmArc = computeArcPhysics(hub, close, 2, drn, 1.0, { zones: [], barriers: [] });
  assert.equal(calmArc.grounded, false);
  assert.equal(calmArc.blocked, false);

  const stormArc = computeArcPhysics(hub, close, 2, drn, 1.0, prob.hazards);
  assert.equal(stormArc.grounded, true, 'drone must be grounded when storm_severity > 0.55');
  assert.equal(stormArc.blocked, true);

  const rangeArc = computeArcPhysics(hub, far, 2, drn, 1.0, { zones: [], barriers: [] });
  assert.equal(rangeArc.rangeExceeded, true);
  assert.equal(rangeArc.blocked, true);
});

test('3D airspace conflict detection, auto-resolution, and auditor enforcement', () => {
  const prob = problemFromDict({
    depot: { id: 'D0', lat: 48.0, lon: 11.0, kind: 'depot', due_time: 2000 },
    customers: [
      { id: 'A1', lat: 48.0, lon: 16.0, kind: 'customer', airport: true, demand: 10, due_time: 2000, turnaround_minutes: 0 },
      { id: 'A2', lat: 48.0, lon: 16.05, kind: 'customer', airport: true, demand: 10, due_time: 2000, turnaround_minutes: 0 },
    ],
    stations: [],
    vehicles: [
      { id: 'P1', mode: 'cargo_plane', capacity: 30, fuel_liters: 40000, max_range_km: 5000, turnaround_minutes: 0, max_route_minutes: 2000 },
      { id: 'P2', mode: 'cargo_plane', capacity: 30, fuel_liters: 40000, max_range_km: 5000, turnaround_minutes: 0, max_route_minutes: 2000 },
    ],
    road_factor: 1.0,
  });
  const leg1 = computeArcPhysics(prob.depot, prob.customers[0], 10, prob.vehicles[0], 1.0);
  const ret1 = computeArcPhysics(prob.customers[0], prob.depot, 0, prob.vehicles[0], 1.0);
  const leg2 = computeArcPhysics(prob.depot, prob.customers[1], 10, prob.vehicles[1], 1.0);
  const ret2 = computeArcPhysics(prob.customers[1], prob.depot, 0, prob.vehicles[1], 1.0);

  // Inject deliberate same-altitude, simultaneous departure conflict (FL310 eastbound)
  const conflictingResult = {
    routes: {
      P1: {
        mode: 'cargo_plane',
        customer_order: ['A1'],
        distance_km: leg1.km + ret1.km,
        energy_used_kwh: leg1.kwh + ret1.kwh,
        events: [
          { node_id: 'D0', kind: 'depot', arrival_min: 0, departure_min: 0, battery_arrival_kwh: 40000, battery_departure_kwh: 40000, load_after: 0, altitude_m: 9450 },
          { node_id: 'A1', kind: 'customer', arrival_min: leg1.travelMin, departure_min: leg1.travelMin, battery_arrival_kwh: 40000 - leg1.kwh, battery_departure_kwh: 40000 - leg1.kwh, load_after: 10, altitude_m: 9450 },
          { node_id: 'D0', kind: 'depot_return', arrival_min: leg1.travelMin + ret1.travelMin, departure_min: leg1.travelMin + ret1.travelMin, battery_arrival_kwh: 40000 - leg1.kwh - ret1.kwh, battery_departure_kwh: 40000 - leg1.kwh - ret1.kwh, load_after: 10, altitude_m: 9140 },
        ],
      },
      P2: {
        mode: 'cargo_plane',
        customer_order: ['A2'],
        distance_km: leg2.km + ret2.km,
        energy_used_kwh: leg2.kwh + ret2.kwh,
        events: [
          { node_id: 'D0', kind: 'depot', arrival_min: 0, departure_min: 0, battery_arrival_kwh: 40000, battery_departure_kwh: 40000, load_after: 0, altitude_m: 9450 },
          { node_id: 'A2', kind: 'customer', arrival_min: leg2.travelMin, departure_min: leg2.travelMin, battery_arrival_kwh: 40000 - leg2.kwh, battery_departure_kwh: 40000 - leg2.kwh, load_after: 10, altitude_m: 9450 },
          { node_id: 'D0', kind: 'depot_return', arrival_min: leg2.travelMin + ret2.travelMin, departure_min: leg2.travelMin + ret2.travelMin, battery_arrival_kwh: 40000 - leg2.kwh - ret2.kwh, battery_departure_kwh: 40000 - leg2.kwh - ret2.kwh, load_after: 10, altitude_m: 9140 },
        ],
      },
    },
    unassigned_customers: [],
  };

  const detected = detectAirspaceConflicts(prob, conflictingResult.routes);
  assert.ok(detected.length >= 1, 'must detect simultaneous same-FL separation breach');
  const badAudit = auditSolution(prob, conflictingResult);
  assert.equal(badAudit.feasible, false, 'auditor must reject unresolved airspace conflict');
  assert.ok(badAudit.violations.some((v) => v.includes('[airspace]')));

  const resolved = resolveAirspaceConflicts(prob, conflictingResult.routes);
  assert.equal(resolved.report.airspace_safe, true, 'auto-resolver must eliminate all airspace conflicts');
  assert.ok(resolved.report.conflicts_resolved >= 1);
  const goodAudit = auditSolution(prob, { ...conflictingResult, routes: resolved.routes });
  assert.equal(goodAudit.feasible, true, `deconflicted routes must pass audit: ${goodAudit.violations.join('; ')}`);
  assert.equal(goodAudit.airspace_conflicts, 0);
});

test('eurasia_corridor preset solves with all 4 modes, 0 airspace conflicts, and full audit pass', async () => {
  const eurasia = makeEurasiaCorridorInstance();
  const { formatted } = await solveEvrp(eurasia, { iterations: 90, seed: 2026 });
  assert.equal(formatted.status, 'FEASIBLE');
  assert.equal(formatted.unassigned_customers.length, 0);
  assert.equal(formatted.audit_valid, true, `violations: ${formatted.audit_violations.join('; ')}`);
  assert.equal(formatted.metadata.airspace_report.airspace_safe, true);
  assert.equal(formatted.metadata.airspace_report.remaining_conflicts, 0);
  assert.ok(formatted.metadata.total_fuel_liters > 0);
  assert.ok(formatted.metadata.total_co2_kg > 0);
  const usedModes = Object.keys(formatted.metadata.fleet_modes).sort();
  assert.deepEqual(usedModes, ['cargo_plane', 'drone', 'ev_truck', 'ice_truck']);
  // Verify ICE route follows eastbound corridor without backtracking to Minsk
  const iceOrder = formatted.routes.ICE_SILK_1.customer_order;
  assert.equal(iceOrder.length, 5);
  assert.ok(iceOrder.indexOf('C_WAW') < iceOrder.indexOf('C_MSQ'));
  assert.ok(iceOrder.indexOf('C_MSQ') < iceOrder.indexOf('C_ALA'));
  assert.ok(iceOrder.indexOf('C_ALA') < iceOrder.indexOf('C_URC'));
  assert.ok(iceOrder.indexOf('C_MSQ') < iceOrder.indexOf('C_NQZ'));
});

test('intermodal transshipment & tandem drone-truck precedence and auditor rejection', async () => {
  const intermodal = makeIntermodalTandemInstance();
  const { rawResult, formatted } = await solveEvrp(intermodal, { iterations: 60, seed: 2026 });
  assert.equal(formatted.status, 'FEASIBLE');
  assert.equal(formatted.audit_valid, true, `violations: ${formatted.audit_violations.join('; ')}`);
  assert.equal(formatted.metadata.intermodal_handoffs.length, 1);
  assert.equal(formatted.metadata.tandem_sync_events.length, 1);

  const handoff = formatted.metadata.intermodal_handoffs[0];
  assert.ok(handoff.inbound_arrival_min > 15, 'plane must actually fly Munich -> Prague');
  assert.ok(
    handoff.outbound_departure_min >= handoff.inbound_arrival_min + handoff.transfer_minutes - 1e-3,
    'truck must wait for plane arrival + transfer buffer',
  );

  const tandem = formatted.metadata.tandem_sync_events[0];
  assert.ok(tandem.drone_launch_min >= tandem.carrier_arrival_min + 2 - 1e-3);
  assert.ok(tandem.carrier_depart_min >= tandem.drone_recover_min - 1e-3);

  // Tamper 1: force truck to depart BEFORE plane arrives + handling window
  const earlyTruck = structuredClone(rawResult);
  earlyTruck.routes.EV_PRG_1.events[0].departure_min = 0;
  earlyTruck.routes.EV_PRG_1.events[0].hold_minutes = 0;
  const badHandoff = auditSolution(intermodal, earlyTruck, {
    physicsParams: resolvePhysicsParams(intermodal),
  });
  assert.equal(badHandoff.feasible, false);
  assert.ok(badHandoff.violations.some((v) => v.includes('[intermodal]')));

  // Tamper 2: force drone to launch BEFORE truck reaches rendezvous
  const earlyDrone = structuredClone(rawResult);
  earlyDrone.routes.DRN_TANDEM_1.events[0].departure_min = 5;
  earlyDrone.routes.DRN_TANDEM_1.events[0].hold_minutes = 0;
  const badTandem = auditSolution(intermodal, earlyDrone, {
    physicsParams: resolvePhysicsParams(intermodal),
  });
  assert.equal(badTandem.feasible, false);
  assert.ok(badTandem.violations.some((v) => v.includes('[tandem]')));
});

test('no-fly zone detection and auditor rejection', () => {
  const nfzProblem = problemFromDict({
    depot: { id: 'D0', x: 0, y: 0, kind: 'depot', ready_time: 0, due_time: 600 },
    customers: [{ id: 'C1', x: 20, y: 0, kind: 'customer', demand: 2, ready_time: 0, due_time: 600, service_minutes: 5 }],
    stations: [],
    vehicles: [{ id: 'DRN_1', mode: 'drone', capacity: 5, battery_kwh: 5, initial_charge_kwh: 5, reserve_kwh: 0.5, consumption_kwh_per_km: 0.08, speed_kmph: 60, max_range_km: 30, cruise_altitude_m: 150 }],
    hazards: {
      zones: [],
      barriers: [],
      disabled_stations: [],
      no_fly_zones: [{ id: 'NFZ_BASE', x: 10, y: 0, radius_km: 3, label: 'Restricted Airspace' }],
    },
  });
  const fakeRoute = {
    DRN_1: {
      events: [
        { node_id: 'D0', kind: 'depot', arrival_min: 0, departure_min: 0 },
        { node_id: 'C1', kind: 'customer', arrival_min: 22, departure_min: 27, altitude_m: 150 },
      ],
    },
  };
  const breaches = detectNoFlyViolations(nfzProblem, fakeRoute);
  assert.equal(breaches.length, 1);
  assert.equal(breaches[0].zone_id, 'NFZ_BASE');
  const audit = auditSolution(nfzProblem, { routes: fakeRoute, unassigned_customers: [] });
  assert.equal(audit.feasible, false);
  assert.ok(audit.violations.some((v) => v.includes('no-fly zone')));
});

test('OSRM routing adapter handles mocked live response, LRU cache, and offline fallback', async () => {
  clearRoutingCache();
  const geo = problemFromDict({
    depot: { id: 'D_A', lat: 48.1351, lon: 11.5820, kind: 'depot', ready_time: 0, due_time: 900 },
    customers: [{ id: 'C_B', lat: 47.9972, lon: 11.3408, kind: 'customer', demand: 10, ready_time: 0, due_time: 900, service_minutes: 10 }],
    stations: [],
    vehicles: [{ id: 'EV_1', mode: 'ev_truck', capacity: 50, battery_kwh: 120, initial_charge_kwh: 120, reserve_kwh: 10, consumption_kwh_per_km: 0.7, speed_kmph: 70 }],
    road_factor: 1.18,
  });

  // 1. Mocked live OSRM table + route geometry response
  let callCount = 0;
  const mockFetchOk = async (url) => {
    callCount++;
    if (String(url).includes('/table/v1/driving/')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          code: 'Ok',
          distances: [[0, 29400], [29800, 0]],
          durations: [[0, 1680], [1710, 0]],
        }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({
        code: 'Ok',
        routes: [{ geometry: { coordinates: [[11.582, 48.1351], [11.45, 48.06], [11.3408, 47.9972]] } }],
      }),
    };
  };

  const liveRes = await resolveRouting(geo, {
    routing_provider: 'osrm',
    fetchImpl: mockFetchOk,
    polylinePairs: [['D_A', 'C_B']],
  });
  assert.equal(liveRes.provider, 'osrm');
  assert.equal(liveRes.fallback_used, false);
  assert.equal(liveRes.cache_hit, false);
  assert.equal(liveRes.arcs['D_A->C_B'].km, 29.4);
  assert.equal(liveRes.arcs['D_A->C_B'].min, 28);
  assert.equal(liveRes.polylines['D_A->C_B'].length, 3);
  assert.deepEqual(liveRes.polylines['D_A->C_B'][0], [48.1351, 11.582]);

  // 2. Verify LRU cache hit (no extra fetch call)
  const beforeCalls = callCount;
  const cachedRes = await resolveRouting(geo, { routing_provider: 'osrm', fetchImpl: mockFetchOk });
  assert.equal(cachedRes.cache_hit, true);
  assert.equal(callCount, beforeCalls);

  // 3. Offline/error fallback to deterministic Haversine × road_factor
  const offlineRes = await resolveRouting(geo, {
    routing_provider: 'osrm',
    bypassCache: true,
    fetchImpl: async () => { throw new Error('network offline'); },
  });
  assert.equal(offlineRes.provider, 'haversine');
  assert.equal(offlineRes.fallback_used, true);
  assert.ok(offlineRes.fallback_reason.includes('offline'));
  assert.ok(offlineRes.arcs['D_A->C_B'].km > 25 && offlineRes.arcs['D_A->C_B'].km < 35);
});

