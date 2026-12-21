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
  getPresetScenarios,
  problemFromDict,
  resolvePhysicsParams,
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
    assert.equal(health.version, '0.9.0');
    assert.ok(health.features.includes('terrain_physics'));
    assert.ok(health.features.includes('neuro_guidance'));

    // Presets
    const presetsResp = await (await fetch(`${base}/v1/presets`)).json();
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
  } finally {
    await new Promise((resolve) => srv.close(resolve));
  }
});
