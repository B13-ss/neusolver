/**
 * NeuSolver v1.1.0 (NOVA Route) — Backward-compatible barrel module.
 * Core implementation lives in focused ES modules under ./src/engine/.
 */

export {
  VEHICLE_MODES,
  INFRA_NODE_KINDS,
  ALL_NODE_KINDS,
  DEFAULT_CC_CV_CURVE,
  bearingDeg,
  headingDirection,
  isAerialMode,
  isFuelMode,
  isGroundMode,
  vehicleCanServeCustomer,
  isStationCompatible,
  loadBanditPriors,
  validateChargingCurve,
  ccCvChargingMinutes,
  normalizeNode,
  normalizeVehicle,
  normalizeHazards,
  normalizeIntermodalLinks,
  problemFromDict,
  resolvePhysicsParams,
  getEffectiveBatteryKwh,
} from './src/engine/models.js';

export {
  computeArcHazard,
  computeArcPhysics,
  stationRefillDurationMinutes,
  stationEventKind,
} from './src/engine/physics.js';

export {
  FLIGHT_LEVELS,
  formatFlightLevel,
  flightLevelForBearing,
  checkNoFlyZones,
  detectNoFlyViolations,
  detectAirspaceConflicts,
  resolveAirspaceConflicts,
} from './src/engine/airspace.js';

export {
  buildHaversineMatrix,
  clearRoutingCache,
  createRoutingContext,
  fetchSolvedPolylines,
  resolveRouting,
} from './src/engine/routing_provider.js';

export { auditSolution } from './src/engine/auditor.js';

export {
  buildEdgeFeaturesAndScores,
  computeProblemGuidance,
  RouteEvaluator,
  applyIntermodalSync,
  solveEvrp,
  solveMilp,
} from './src/engine/solver.js';

export {
  makeSyntheticSchneiderInstance,
  makeBavariaAlpsGeoInstance,
  makeCarpathiansGeoInstance,
  makeEurasiaCorridorInstance,
  makeIntermodalTandemInstance,
  getPresetScenarios,
} from './src/engine/presets.js';

export {
  WORLD_CITIES,
  CITY_BY_ID,
  findCity,
  buildVehicleTemplate,
  buildCustomCorridorProblem,
} from './src/engine/world_catalog.js';
