/**
 * NeuSolver 2.0 — Global City/Hub Catalog & Dynamic Corridor Generator.
 * Enables building solvable multi-modal logistics problems between ANY origin
 * and destination worldwide (not locked to Germany -> China).
 */

import { haversineKm } from '../../physics.js';
import { problemFromDict, round } from './models.js';

export const WORLD_CITIES = [
  // Tunisia
  { id: 'TN_TUN', name: 'Tunis', country: 'Tunisia', region: 'North Africa', lat: 36.8065, lon: 10.1815, elevation_m: 15, airport: true },
  { id: 'TN_SFA', name: 'Sfax', country: 'Tunisia', region: 'North Africa', lat: 34.7406, lon: 10.7603, elevation_m: 20, airport: true },
  { id: 'TN_SOU', name: 'Sousse', country: 'Tunisia', region: 'North Africa', lat: 35.8256, lon: 10.6369, elevation_m: 18, airport: false },
  { id: 'TN_BIZ', name: 'Bizerte', country: 'Tunisia', region: 'North Africa', lat: 37.2744, lon: 9.8739, elevation_m: 12, airport: false },
  { id: 'TN_DJE', name: 'Djerba', country: 'Tunisia', region: 'North Africa', lat: 33.8076, lon: 10.8451, elevation_m: 8, airport: true },
  { id: 'TN_GAB', name: 'Gabes', country: 'Tunisia', region: 'North Africa', lat: 33.8815, lon: 10.0982, elevation_m: 10, airport: false },

  // Japan
  { id: 'JP_TYO', name: 'Tokyo', country: 'Japan', region: 'East Asia', lat: 35.6762, lon: 139.6503, elevation_m: 40, airport: true },
  { id: 'JP_OSA', name: 'Osaka', country: 'Japan', region: 'East Asia', lat: 34.6937, lon: 135.5023, elevation_m: 20, airport: true },
  { id: 'JP_NGO', name: 'Nagoya', country: 'Japan', region: 'East Asia', lat: 35.1815, lon: 136.9066, elevation_m: 15, airport: true },
  { id: 'JP_FUK', name: 'Fukuoka', country: 'Japan', region: 'East Asia', lat: 33.5902, lon: 130.4017, elevation_m: 12, airport: true },
  { id: 'JP_CTS', name: 'Sapporo', country: 'Japan', region: 'East Asia', lat: 43.0618, lon: 141.3545, elevation_m: 26, airport: true },
  { id: 'JP_YOK', name: 'Yokohama', country: 'Japan', region: 'East Asia', lat: 35.4437, lon: 139.6380, elevation_m: 18, airport: false },

  // Germany & Central Europe
  { id: 'DE_MUC', name: 'Munich', country: 'Germany', region: 'Europe', lat: 48.1351, lon: 11.5820, elevation_m: 519, airport: true },
  { id: 'DE_BER', name: 'Berlin', country: 'Germany', region: 'Europe', lat: 52.5200, lon: 13.4050, elevation_m: 34, airport: true },
  { id: 'DE_FRA', name: 'Frankfurt', country: 'Germany', region: 'Europe', lat: 50.1109, lon: 8.6821, elevation_m: 112, airport: true },
  { id: 'DE_HAM', name: 'Hamburg', country: 'Germany', region: 'Europe', lat: 53.5511, lon: 9.9937, elevation_m: 6, airport: true },
  { id: 'CZ_PRG', name: 'Prague', country: 'Czechia', region: 'Europe', lat: 50.0755, lon: 14.4378, elevation_m: 235, airport: true },
  { id: 'PL_WAW', name: 'Warsaw', country: 'Poland', region: 'Europe', lat: 52.2297, lon: 21.0122, elevation_m: 100, airport: true },
  { id: 'FR_PAR', name: 'Paris', country: 'France', region: 'Europe', lat: 48.8566, lon: 2.3522, elevation_m: 35, airport: true },
  { id: 'FR_MRS', name: 'Marseille', country: 'France', region: 'Europe', lat: 43.2965, lon: 5.3698, elevation_m: 12, airport: true },
  { id: 'IT_MIL', name: 'Milan', country: 'Italy', region: 'Europe', lat: 45.4642, lon: 9.1900, elevation_m: 122, airport: true },
  { id: 'IT_ROM', name: 'Rome', country: 'Italy', region: 'Europe', lat: 41.9028, lon: 12.4964, elevation_m: 21, airport: true },
  { id: 'ES_MAD', name: 'Madrid', country: 'Spain', region: 'Europe', lat: 40.4168, lon: -3.7038, elevation_m: 667, airport: true },
  { id: 'GB_LON', name: 'London', country: 'United Kingdom', region: 'Europe', lat: 51.5072, lon: -0.1276, elevation_m: 11, airport: true },

  // MENA
  { id: 'MA_CAS', name: 'Casablanca', country: 'Morocco', region: 'North Africa', lat: 33.5731, lon: -7.5898, elevation_m: 50, airport: true },
  { id: 'EG_CAI', name: 'Cairo', country: 'Egypt', region: 'MENA', lat: 30.0444, lon: 31.2357, elevation_m: 23, airport: true },
  { id: 'SA_RUH', name: 'Riyadh', country: 'Saudi Arabia', region: 'MENA', lat: 24.7136, lon: 46.6753, elevation_m: 612, airport: true },
  { id: 'SA_JED', name: 'Jeddah', country: 'Saudi Arabia', region: 'MENA', lat: 21.4858, lon: 39.1925, elevation_m: 12, airport: true },
  { id: 'AE_DXB', name: 'Dubai', country: 'UAE', region: 'MENA', lat: 25.2048, lon: 55.2708, elevation_m: 5, airport: true },
  { id: 'TR_IST', name: 'Istanbul', country: 'Turkey', region: 'Eurasia', lat: 41.0082, lon: 28.9784, elevation_m: 40, airport: true },

  // Central / South / East Asia
  { id: 'KZ_ALA', name: 'Almaty', country: 'Kazakhstan', region: 'Central Asia', lat: 43.2220, lon: 76.8512, elevation_m: 787, airport: true },
  { id: 'IN_DEL', name: 'New Delhi', country: 'India', region: 'South Asia', lat: 28.6139, lon: 77.2090, elevation_m: 216, airport: true },
  { id: 'CN_SHA', name: 'Shanghai', country: 'China', region: 'East Asia', lat: 31.2304, lon: 121.4737, elevation_m: 4, airport: true },
  { id: 'CN_BJS', name: 'Beijing', country: 'China', region: 'East Asia', lat: 39.9042, lon: 116.4074, elevation_m: 43, airport: true },
  { id: 'CN_URC', name: 'Urumqi', country: 'China', region: 'East Asia', lat: 43.8256, lon: 87.6168, elevation_m: 800, airport: true },
  { id: 'KR_SEL', name: 'Seoul', country: 'South Korea', region: 'East Asia', lat: 37.5665, lon: 126.9780, elevation_m: 38, airport: true },
  { id: 'SG_SIN', name: 'Singapore', country: 'Singapore', region: 'Southeast Asia', lat: 1.3521, lon: 103.8198, elevation_m: 15, airport: true },

  // Americas
  { id: 'US_NYC', name: 'New York', country: 'United States', region: 'Americas', lat: 40.7128, lon: -74.0060, elevation_m: 10, airport: true },
  { id: 'US_LAX', name: 'Los Angeles', country: 'United States', region: 'Americas', lat: 34.0522, lon: -118.2437, elevation_m: 89, airport: true },
  { id: 'BR_GRU', name: 'Sao Paulo', country: 'Brazil', region: 'Americas', lat: -23.5505, lon: -46.6333, elevation_m: 760, airport: true },
];

export const CITY_BY_ID = new Map(WORLD_CITIES.map((c) => [c.id, c]));

export function findCity(cityOrId) {
  if (!cityOrId) return null;
  if (typeof cityOrId === 'object' && Number.isFinite(Number(cityOrId.lat)) && Number.isFinite(Number(cityOrId.lon))) {
    return {
      id: String(cityOrId.id ?? 'CUSTOM'),
      name: String(cityOrId.name ?? 'Custom Hub'),
      country: String(cityOrId.country ?? 'Custom'),
      lat: Number(cityOrId.lat),
      lon: Number(cityOrId.lon),
      elevation_m: Number(cityOrId.elevation_m ?? 0),
      airport: cityOrId.airport !== false,
    };
  }
  const key = String(cityOrId).trim().toLowerCase();
  return WORLD_CITIES.find(
    (c) => c.id.toLowerCase() === key || c.name.toLowerCase() === key || c.country.toLowerCase() === key,
  ) ?? null;
}

function makeSeededRand(seed = 2026) {
  let s = (Number(seed) >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function buildVehicleTemplate(mode, index = 1, overrides = {}) {
  const pad = String(index).padStart(3, '0');
  if (mode === 'ice_truck') {
    return {
      id: overrides.id ?? `ICE-${pad}`,
      mode: 'ice_truck',
      capacity: Number(overrides.capacity ?? 120),
      fuel_liters: Number(overrides.fuel_liters ?? 600),
      initial_fuel_liters: Number(overrides.initial_fuel_liters ?? overrides.fuel_liters ?? 600),
      reserve_fuel_liters: Number(overrides.reserve_fuel_liters ?? 50),
      fuel_l_per_100km: Number(overrides.fuel_l_per_100km ?? 28),
      refuel_rate_lpm: Number(overrides.refuel_rate_lpm ?? 95),
      speed_kmph: Number(overrides.speed_kmph ?? 80),
      max_route_minutes: Number(overrides.max_route_minutes ?? 14400),
      fixed_cost_km: Number(overrides.fixed_cost_km ?? 90),
      ...(overrides.home_node_id ? { home_node_id: overrides.home_node_id } : {}),
    };
  }
  if (mode === 'cargo_plane') {
    return {
      id: overrides.id ?? `AIR-${pad}`,
      mode: 'cargo_plane',
      capacity: Number(overrides.capacity ?? 220),
      fuel_liters: Number(overrides.fuel_liters ?? 68000),
      initial_fuel_liters: Number(overrides.initial_fuel_liters ?? overrides.fuel_liters ?? 68000),
      reserve_fuel_liters: Number(overrides.reserve_fuel_liters ?? 6000),
      jet_fuel_l_per_km: Number(overrides.jet_fuel_l_per_km ?? 3.1),
      cruise_speed_kmph: Number(overrides.cruise_speed_kmph ?? 840),
      max_range_km: Number(overrides.max_range_km ?? 11500),
      turnaround_minutes: Number(overrides.turnaround_minutes ?? 45),
      jet_stream_kmh: Number(overrides.jet_stream_kmh ?? 50),
      max_route_minutes: Number(overrides.max_route_minutes ?? 14400),
      fixed_cost_km: Number(overrides.fixed_cost_km ?? 180),
      ...(overrides.home_node_id ? { home_node_id: overrides.home_node_id } : {}),
    };
  }
  if (mode === 'drone') {
    return {
      id: overrides.id ?? `DRN-${pad}`,
      mode: 'drone',
      capacity: Number(overrides.capacity ?? 12),
      battery_kwh: Number(overrides.battery_kwh ?? 6.5),
      initial_charge_kwh: Number(overrides.initial_charge_kwh ?? overrides.battery_kwh ?? 6.5),
      reserve_kwh: Number(overrides.reserve_kwh ?? 0.6),
      consumption_kwh_per_km: Number(overrides.consumption_kwh_per_km ?? 0.08),
      speed_kmph: Number(overrides.speed_kmph ?? 72),
      max_range_km: Number(overrides.max_range_km ?? 45),
      max_wind_severity: Number(overrides.max_wind_severity ?? 0.65),
      cruise_altitude_m: Number(overrides.cruise_altitude_m ?? 180),
      swap_minutes: Number(overrides.swap_minutes ?? 3),
      max_route_minutes: Number(overrides.max_route_minutes ?? 14400),
      fixed_cost_km: Number(overrides.fixed_cost_km ?? 20),
      ...(overrides.home_node_id ? { home_node_id: overrides.home_node_id } : {}),
    };
  }
  return {
    id: overrides.id ?? `EV-${pad}`,
    mode: 'ev_truck',
    capacity: Number(overrides.capacity ?? 100),
    battery_kwh: Number(overrides.battery_kwh ?? 240),
    initial_charge_kwh: Number(overrides.initial_charge_kwh ?? overrides.battery_kwh ?? 240),
    reserve_kwh: Number(overrides.reserve_kwh ?? 20),
    consumption_kwh_per_km: Number(overrides.consumption_kwh_per_km ?? 0.85),
    speed_kmph: Number(overrides.speed_kmph ?? 75),
    max_route_minutes: Number(overrides.max_route_minutes ?? 14400),
    fixed_cost_km: Number(overrides.fixed_cost_km ?? 65),
    ...(overrides.home_node_id ? { home_node_id: overrides.home_node_id } : {}),
  };
}

function interpolateGreatCircle(a, b, frac) {
  const toRad = Math.PI / 180;
  const toDeg = 180 / Math.PI;
  const lat1 = a.lat * toRad;
  const lon1 = a.lon * toRad;
  const lat2 = b.lat * toRad;
  const lon2 = b.lon * toRad;
  const d = 2 * Math.asin(Math.sqrt(
    Math.sin((lat2 - lat1) / 2) ** 2 +
    Math.cos(lat1) * Math.cos(lat2) * Math.sin((lon2 - lon1) / 2) ** 2,
  ));
  if (d < 1e-6) return { lat: a.lat, lon: a.lon };
  const A = Math.sin((1 - frac) * d) / Math.sin(d);
  const B = Math.sin(frac * d) / Math.sin(d);
  const x = A * Math.cos(lat1) * Math.cos(lon1) + B * Math.cos(lat2) * Math.cos(lon2);
  const y = A * Math.cos(lat1) * Math.sin(lon1) + B * Math.cos(lat2) * Math.sin(lon2);
  const z = A * Math.sin(lat1) + B * Math.sin(lat2);
  return {
    lat: round(Math.atan2(z, Math.hypot(x, y)) * toDeg, 4),
    lon: round(Math.atan2(y, x) * toDeg, 4),
  };
}

/**
 * Generates a fully valid, solvable global corridor problem for ANY origin & destination.
 */
export function buildCustomCorridorProblem({
  origin = 'TN_TUN',
  destination = 'JP_TYO',
  extraStops = 4,
  customStops = [],
  fleetCounts = { ev_truck: 2, ice_truck: 1, cargo_plane: 1, drone: 2 },
  customVehicles = null,
  seed = 2026,
  ambientTempC = 18,
  windHeadwindKmh = 10,
  includeHazards = false,
} = {}) {
  const orig = findCity(origin) ?? findCity('TN_TUN');
  const dest = findCity(destination) ?? findCity('JP_TYO');
  const rand = makeSeededRand(seed);
  const distKm = haversineKm(orig.lat, orig.lon, dest.lat, dest.lon);
  const isLongHaul = distKm > 600;
  const maxRouteMin = isLongHaul ? 18000 : 2400;

  const depot = {
    id: `DEP_${orig.id}`,
    name: `${orig.name} Central Depot`,
    kind: 'depot',
    lat: orig.lat,
    lon: orig.lon,
    elevation_m: orig.elevation_m ?? 15,
    ready_time: 0,
    due_time: maxRouteMin,
  };

  const stations = [];
  // Regional EV charger & fuel station near origin
  stations.push({
    id: `CHG_${orig.id}`,
    name: `${orig.name} EV Fast Hub`,
    kind: 'station',
    lat: round(orig.lat + 0.08, 4),
    lon: round(orig.lon + 0.09, 4),
    elevation_m: orig.elevation_m ?? 15,
    charging_power_kw: 180,
  });
  stations.push({
    id: `FUEL_${orig.id}`,
    name: `${orig.name} Diesel Hub`,
    kind: 'fuel_station',
    lat: round(orig.lat - 0.07, 4),
    lon: round(orig.lon + 0.06, 4),
    elevation_m: orig.elevation_m ?? 15,
    refuel_rate_lpm: 110,
  });

  // Origin & Destination Airports + Drone Launch Hub
  const origAirId = `APT_${orig.id}`;
  const destAirId = `APT_${dest.id}`;
  const destDroneHubId = `DHUB_${dest.id}`;

  stations.push({
    id: origAirId,
    name: `${orig.name} Cargo Airport`,
    kind: 'airport',
    lat: round(orig.lat + 0.03, 4),
    lon: round(orig.lon - 0.04, 4),
    elevation_m: orig.elevation_m ?? 15,
    turnaround_minutes: 45,
    refuel_rate_lpm: 2200,
  });

  if (dest.id !== orig.id) {
    stations.push({
      id: destAirId,
      name: `${dest.name} Cargo Airport`,
      kind: 'airport',
      lat: round(dest.lat + 0.02, 4),
      lon: round(dest.lon - 0.03, 4),
      elevation_m: dest.elevation_m ?? 20,
      turnaround_minutes: 45,
      refuel_rate_lpm: 2200,
    });
    stations.push({
      id: destDroneHubId,
      name: `${dest.name} Drone Micro-Hub`,
      kind: 'drone_hub',
      lat: round(dest.lat - 0.02, 4),
      lon: round(dest.lon + 0.02, 4),
      elevation_m: dest.elevation_m ?? 20,
      swap_minutes: 3,
    });
    stations.push({
      id: `CHG_${dest.id}`,
      name: `${dest.name} EV Fast Hub`,
      kind: 'station',
      lat: round(dest.lat - 0.06, 4),
      lon: round(dest.lon - 0.05, 4),
      elevation_m: dest.elevation_m ?? 20,
      charging_power_kw: 180,
    });
  }

  // Automatic great-circle refueling airports for ultra-long corridors (> 4500 km)
  if (distKm > 4500) {
    const nRelays = Math.min(4, Math.floor(distKm / 3800));
    for (let i = 1; i <= nRelays; i++) {
      const frac = i / (nRelays + 1);
      const mid = interpolateGreatCircle(orig, dest, frac);
      stations.push({
        id: `APT_RELAY_${i}`,
        name: `Corridor Hub ${i}`,
        kind: 'airport',
        lat: mid.lat,
        lon: mid.lon,
        elevation_m: 120,
        turnaround_minutes: 40,
        refuel_rate_lpm: 2400,
      });
    }
  }

  const customers = [];
  const counts = {
    ev_truck: Math.max(0, Number(fleetCounts?.ev_truck ?? 0)),
    ice_truck: Math.max(0, Number(fleetCounts?.ice_truck ?? 0)),
    cargo_plane: Math.max(0, Number(fleetCounts?.cargo_plane ?? 0)),
    drone: Math.max(0, Number(fleetCounts?.drone ?? 0)),
  };

  // Destination primary delivery stop
  if (dest.id !== orig.id) {
    customers.push({
      id: `DST_${dest.id}`,
      name: `${dest.name} Main Terminal`,
      kind: 'customer',
      lat: dest.lat,
      lon: dest.lon,
      elevation_m: dest.elevation_m ?? 20,
      demand: 25,
      ready_time: 0,
      due_time: maxRouteMin,
      service_minutes: 30,
      airport: true,
      ...(isLongHaul && counts.cargo_plane > 0 ? { required_mode: 'cargo_plane' } : {}),
    });
  }

  // Append user-specified custom stops
  customStops.forEach((s, i) => {
    customers.push({
      id: String(s.id ?? `STOP_${i + 1}`),
      name: String(s.name ?? `Delivery ${i + 1}`),
      kind: 'customer',
      lat: Number(s.lat),
      lon: Number(s.lon),
      elevation_m: Number(s.elevation_m ?? 15),
      demand: Math.max(1, Number(s.demand ?? 10)),
      ready_time: Math.max(0, Number(s.ready_time ?? 0)),
      due_time: Math.max(60, Number(s.due_time ?? maxRouteMin)),
      service_minutes: Math.max(1, Number(s.service_minutes ?? 12)),
      ...(s.airport ? { airport: true } : {}),
      ...(s.required_mode ? { required_mode: s.required_mode } : {}),
    });
  });

  // Generate local/corridor stops around origin (EV/ICE) and destination (drones)
  const nGen = Math.max(0, Math.min(40, Number(extraStops ?? 0)));
  for (let i = 0; i < nGen; i++) {
    const useDroneAtDest = counts.drone > 0 && dest.id !== orig.id && i % 4 === 3;
    const useAirRelay = isLongHaul && counts.cargo_plane > 0 && i % 4 === 2;
    if (useDroneAtDest) {
      const ang = (rand() * 2 * Math.PI);
      const rDeg = 0.03 + rand() * 0.08;
      customers.push({
        id: `C_DRN_${i + 1}`,
        name: `${dest.name} Drop ${i + 1}`,
        kind: 'customer',
        lat: round(dest.lat - 0.02 + Math.sin(ang) * rDeg, 4),
        lon: round(dest.lon + 0.02 + Math.cos(ang) * rDeg, 4),
        elevation_m: dest.elevation_m ?? 20,
        demand: 3,
        ready_time: 0,
        due_time: maxRouteMin,
        service_minutes: 8,
        required_mode: 'drone',
      });
    } else if (useAirRelay) {
      const frac = 0.28 + (i / Math.max(nGen, 1)) * 0.45;
      const mid = interpolateGreatCircle(orig, dest, frac);
      customers.push({
        id: `C_AIR_${i + 1}`,
        name: `Air Corridor ${i + 1}`,
        kind: 'customer',
        lat: mid.lat,
        lon: mid.lon,
        elevation_m: 150,
        demand: 18,
        ready_time: 0,
        due_time: maxRouteMin,
        service_minutes: 25,
        airport: true,
        required_mode: 'cargo_plane',
      });
    } else {
      const ang = (i / Math.max(nGen, 1)) * Math.PI * 2 + rand() * 0.4;
      const rDeg = 0.08 + rand() * 0.42;
      customers.push({
        id: `C_${orig.id}_${i + 1}`,
        name: `${orig.name} Zone ${i + 1}`,
        kind: 'customer',
        lat: round(orig.lat + Math.sin(ang) * rDeg, 4),
        lon: round(orig.lon + Math.cos(ang) * rDeg, 4),
        elevation_m: orig.elevation_m ?? 20,
        demand: 8 + Math.floor(rand() * 14),
        ready_time: 0,
        due_time: maxRouteMin,
        service_minutes: 12,
        allowed_modes: counts.ev_truck > 0 || counts.ice_truck > 0 ? ['ev_truck', 'ice_truck'] : undefined,
      });
    }
  }

  // Ensure at least one customer exists
  if (customers.length === 0) {
    customers.push({
      id: `C_${orig.id}_1`,
      name: `${orig.name} Regional Hub`,
      kind: 'customer',
      lat: round(orig.lat + 0.14, 4),
      lon: round(orig.lon + 0.16, 4),
      elevation_m: orig.elevation_m ?? 20,
      demand: 15,
      ready_time: 0,
      due_time: maxRouteMin,
      service_minutes: 15,
    });
  }

  // Build fleet
  let vehicles = [];
  if (Array.isArray(customVehicles) && customVehicles.length > 0) {
    vehicles = customVehicles;
  } else {
    for (let i = 1; i <= counts.ev_truck; i++) {
      vehicles.push(buildVehicleTemplate('ev_truck', i, { max_route_minutes: maxRouteMin, battery_kwh: 320, reserve_kwh: 20, consumption_kwh_per_km: 0.72 }));
    }
    for (let i = 1; i <= counts.ice_truck; i++) {
      vehicles.push(buildVehicleTemplate('ice_truck', i, { max_route_minutes: maxRouteMin, fuel_liters: 800 }));
    }
    for (let i = 1; i <= counts.cargo_plane; i++) {
      vehicles.push(buildVehicleTemplate('cargo_plane', i, {
        home_node_id: origAirId,
        max_route_minutes: maxRouteMin,
        max_range_km: Math.max(11500, Math.round(distKm * 1.15)),
        fuel_liters: Math.max(68000, Math.round(distKm * 5.2)),
      }));
    }
    for (let i = 1; i <= counts.drone; i++) {
      vehicles.push(buildVehicleTemplate('drone', i, {
        home_node_id: dest.id !== orig.id ? destDroneHubId : depot.id,
        max_route_minutes: maxRouteMin,
        max_range_km: 55,
      }));
    }
    if (vehicles.length === 0) {
      vehicles.push(buildVehicleTemplate('ev_truck', 1, { max_route_minutes: maxRouteMin }));
    }
  }

  const hazards = { zones: [], barriers: [], disabled_stations: [], no_fly_zones: [] };
  if (includeHazards && distKm > 300) {
    const mid = interpolateGreatCircle(orig, dest, 0.5);
    hazards.zones.push({
      id: 'STORM_1',
      label: 'Corridor Weather Cell',
      lat: mid.lat,
      lon: mid.lon,
      radius: Math.min(280, Math.round(distKm * 0.06)),
      speed_mult: 0.78,
      energy_mult: 1.18,
    });
  }

  return problemFromDict({
    coord_mode: 'latlon',
    depot,
    customers,
    stations,
    vehicles,
    road_factor: 1.16,
    hazards,
    physics_params: {
      ambient_temp_c: Number(ambientTempC ?? 18),
      wind_headwind_kmh: Number(windHeadwindKmh ?? 10),
    },
  });
}
