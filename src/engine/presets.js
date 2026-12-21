/**
 * NeuSolver v1.1.0 (NOVA Route) — Built-in real-world geographic,
 * multi-modal Eurasia corridor, intermodal tandem, and synthetic presets.
 */

import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_PHYSICS_PARAMS } from '../../physics.js';
import {
  DEFAULT_CC_CV_CURVE,
  REPO_ROOT,
  createRng,
  problemFromDict,
  round,
} from './models.js';

export function makeSyntheticSchneiderInstance({
  name = 'c101_21',
  nCustomers = 21,
  nStations = 5,
  clustered = true,
  seed = 101,
  nonlinearCharging = false,
  terrain = false,
} = {}) {
  const rng = createRng(seed);
  const depot = { id: 'D0', x: 40.0, y: 50.0, kind: 'depot', ready_time: 0.0, due_time: 1236.0, elevation_m: terrain ? 180 : 0 };
  const powerKw = 60.0 / 0.8;
  const stations = [];
  for (let i = 0; i < nStations; i++) {
    const angle = (2.0 * Math.PI * i) / Math.max(nStations, 1);
    const sx = round(40.0 + 18.0 * Math.cos(angle), 2);
    const sy = round(50.0 + 18.0 * Math.sin(angle), 2);
    stations.push({
      id: `S${i}`,
      x: sx,
      y: sy,
      kind: 'station',
      ready_time: 0.0,
      due_time: 1236.0,
      charging_power_kw: powerKw,
      elevation_m: terrain ? round(160 + 90 * Math.sin(angle * 2), 1) : 0,
    });
  }

  const centers = clustered ? [[25.0, 35.0], [55.0, 35.0], [40.0, 68.0]] : [[40.0, 50.0]];
  const customers = [];
  for (let i = 1; i <= nCustomers; i++) {
    let x, y;
    if (name.startsWith('rc')) {
      if (i % 2 === 0) {
        const [cx, cy] = centers[i % centers.length];
        x = cx + rng.gauss(0.0, 5.0);
        y = cy + rng.gauss(0.0, 5.0);
      } else {
        x = rng.uniform(15.0, 65.0);
        y = rng.uniform(25.0, 75.0);
      }
    } else if (clustered) {
      const [cx, cy] = centers[i % centers.length];
      x = cx + rng.gauss(0.0, 6.0);
      y = cy + rng.gauss(0.0, 6.0);
    } else {
      x = rng.uniform(15.0, 65.0);
      y = rng.uniform(25.0, 75.0);
    }
    const demand = rng.randint(10, 30);
    const ready = rng.uniform(20.0, 260.0);
    const due = ready + rng.uniform(140.0, 320.0);
    const elev = terrain ? round(120 + 260 * Math.max(0, Math.sin((x - 15) * 0.08) * Math.cos((y - 25) * 0.07) + 0.5), 1) : 0;
    customers.push({
      id: `C${i}`,
      x: round(x, 2),
      y: round(y, 2),
      kind: 'customer',
      demand,
      ready_time: round(ready, 1),
      due_time: round(due, 1),
      service_minutes: 20.0,
      elevation_m: elev,
    });
  }

  const totalDemand = customers.reduce((s, c) => s + c.demand, 0);
  const estMinVeh = Math.max(1, Math.ceil(totalDemand / 200.0));
  const nVeh = Math.max(estMinVeh * 2 + 2, Math.min(customers.length, 25));
  const vehicles = Array.from({ length: nVeh }, (_, i) => ({
    id: `EV_${i}`,
    capacity: 200.0,
    battery_kwh: 75.0,
    initial_charge_kwh: 75.0,
    reserve_kwh: 0.0,
    consumption_kwh_per_km: 1.0,
    speed_kmph: 60.0,
    max_route_minutes: 1236.0,
    fixed_cost_km: 50.0,
    energy_load_factor: terrain ? 0.16 : 0.0,
    charging_curve: nonlinearCharging ? DEFAULT_CC_CV_CURVE : null,
  }));

  const hazards = terrain
    ? {
      zones: [{ id: 'Z1', x: 46, y: 44, radius: 9.5, speed_mult: 0.65, energy_mult: 1.32, label: 'Alpine Wind / Storm' }],
      barriers: [{ id: 'B1', x1: 36, y1: 54, x2: 45, y2: 63, label: 'Closed Pass' }],
      disabled_stations: stations.length > 2 ? ['S2'] : [],
    }
    : { zones: [], barriers: [], disabled_stations: [] };

  return problemFromDict({ depot, customers, stations, vehicles, road_factor: 1.0, hazards });
}

export function makeBavariaAlpsGeoInstance() {
  const depot = { id: 'D_MUC', lat: 48.1351, lon: 11.5820, kind: 'depot', ready_time: 0, due_time: 960, elevation_m: 519 };
  const customers = [
    { id: 'C_STA', lat: 47.9972, lon: 11.3408, kind: 'customer', demand: 25, ready_time: 20, due_time: 420, service_minutes: 15, elevation_m: 587 },
    { id: 'C_WEI', lat: 47.8403, lon: 11.1422, kind: 'customer', demand: 30, ready_time: 45, due_time: 480, service_minutes: 18, elevation_m: 563 },
    { id: 'C_GAP', lat: 47.4917, lon: 11.0955, kind: 'customer', demand: 35, ready_time: 100, due_time: 620, service_minutes: 25, elevation_m: 708 },
    { id: 'C_MIT', lat: 47.4422, lon: 11.2611, kind: 'customer', demand: 20, ready_time: 110, due_time: 660, service_minutes: 18, elevation_m: 913 },
    { id: 'C_TOL', lat: 47.7604, lon: 11.5567, kind: 'customer', demand: 28, ready_time: 40, due_time: 490, service_minutes: 15, elevation_m: 658 },
    { id: 'C_TEG', lat: 47.7119, lon: 11.7583, kind: 'customer', demand: 22, ready_time: 60, due_time: 540, service_minutes: 15, elevation_m: 747 },
    { id: 'C_ROS', lat: 47.8561, lon: 12.1289, kind: 'customer', demand: 32, ready_time: 40, due_time: 510, service_minutes: 20, elevation_m: 446 },
    { id: 'C_ERD', lat: 48.3069, lon: 11.9069, kind: 'customer', demand: 20, ready_time: 30, due_time: 460, service_minutes: 15, elevation_m: 463 },
    { id: 'C_FRE', lat: 48.4028, lon: 11.7489, kind: 'customer', demand: 26, ready_time: 35, due_time: 470, service_minutes: 15, elevation_m: 448 },
    { id: 'C_FFB', lat: 48.1778, lon: 11.2556, kind: 'customer', demand: 24, ready_time: 20, due_time: 430, service_minutes: 15, elevation_m: 517 },
  ];
  const stations = [
    { id: 'S_PEN', lat: 47.7510, lon: 11.3740, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 596 },
    { id: 'S_MUR', lat: 47.6766, lon: 11.2017, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 120, elevation_m: 690 },
    { id: 'S_WEY', lat: 47.8780, lon: 11.7975, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 670 },
    { id: 'S_FSW', lat: 48.2700, lon: 11.6100, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 480 },
  ];
  const vehicles = Array.from({ length: 4 }, (_, i) => ({
    id: `ALP_${i + 1}`,
    capacity: 120,
    battery_kwh: 185,
    initial_charge_kwh: 165,
    reserve_kwh: 14,
    consumption_kwh_per_km: 0.72,
    speed_kmph: 78,
    max_route_minutes: 840,
    fixed_cost_km: 45,
    energy_load_factor: 0.14,
    charging_curve: DEFAULT_CC_CV_CURVE,
  }));
  const hazards = {
    zones: [
      { id: 'Z_FOEHN', lat: 47.63, lon: 11.42, radius_km: 16.0, speed_mult: 0.62, energy_mult: 1.35, label: 'Alpine Snow Squall' },
    ],
    barriers: [
      { id: 'B_PASS', lat1: 47.55, lon1: 11.22, lat2: 47.62, lon2: 11.39, label: 'Avalanche Road Closure' },
    ],
    disabled_stations: [],
  };
  return problemFromDict({
    depot,
    customers,
    stations,
    vehicles,
    road_factor: 1.18,
    coord_mode: 'latlon',
    hazards,
    physics_params: {
      ...DEFAULT_PHYSICS_PARAMS,
      ambient_temp_c: -4.0,
      wind_headwind_kmh: 18.0,
      mass_empty_kg: 5200,
      payload_kg: 2200,
      cd: 0.42,
      frontal_area_m2: 5.8,
      regen_power_kw: 140,
    },
  });
}

export function makeCarpathiansGeoInstance() {
  const depot = { id: 'D_OTP', lat: 44.4268, lon: 26.1025, kind: 'depot', ready_time: 0, due_time: 960, elevation_m: 85 };
  const customers = [
    { id: 'C_PLO', lat: 44.9367, lon: 26.0129, kind: 'customer', demand: 26, ready_time: 30, due_time: 480, service_minutes: 15, elevation_m: 150 },
    { id: 'C_CMP', lat: 45.1282, lon: 25.7381, kind: 'customer', demand: 22, ready_time: 60, due_time: 520, service_minutes: 15, elevation_m: 445 },
    { id: 'C_SIN', lat: 45.3500, lon: 25.5500, kind: 'customer', demand: 30, ready_time: 100, due_time: 620, service_minutes: 20, elevation_m: 860 },
    { id: 'C_PRD', lat: 45.5050, lon: 25.5767, kind: 'customer', demand: 28, ready_time: 120, due_time: 680, service_minutes: 22, elevation_m: 1033 },
    { id: 'C_BV', lat: 45.6579, lon: 25.6012, kind: 'customer', demand: 34, ready_time: 140, due_time: 740, service_minutes: 25, elevation_m: 600 },
    { id: 'C_TGV', lat: 44.9254, lon: 25.4567, kind: 'customer', demand: 24, ready_time: 40, due_time: 520, service_minutes: 16, elevation_m: 280 },
    { id: 'C_BUZ', lat: 45.1500, lon: 26.8233, kind: 'customer', demand: 25, ready_time: 55, due_time: 560, service_minutes: 18, elevation_m: 95 },
    { id: 'C_PIT', lat: 44.8565, lon: 24.8692, kind: 'customer', demand: 28, ready_time: 60, due_time: 600, service_minutes: 20, elevation_m: 287 },
  ];
  const stations = [
    { id: 'S_PLO', lat: 44.9400, lon: 26.0600, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 152 },
    { id: 'S_COM', lat: 45.2528, lon: 25.6361, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 120, elevation_m: 580 },
    { id: 'S_GAI', lat: 44.7186, lon: 25.3186, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 150, elevation_m: 192 },
    { id: 'S_URZ', lat: 44.7167, lon: 26.6333, kind: 'station', ready_time: 0, due_time: 960, charging_power_kw: 120, elevation_m: 60 },
  ];
  const vehicles = Array.from({ length: 4 }, (_, i) => ({
    id: `CAR_${i + 1}`,
    capacity: 110,
    battery_kwh: 220,
    initial_charge_kwh: 190,
    reserve_kwh: 16,
    consumption_kwh_per_km: 0.78,
    speed_kmph: 76,
    max_route_minutes: 900,
    fixed_cost_km: 48,
    energy_load_factor: 0.14,
    charging_curve: DEFAULT_CC_CV_CURVE,
  }));
  const hazards = {
    zones: [
      { id: 'Z_PASS', lat: 45.40, lon: 25.60, radius_km: 20.0, speed_mult: 0.58, energy_mult: 1.4, label: 'Prahova Valley Blizzard' },
    ],
    barriers: [],
    disabled_stations: ['S_COM'],
  };
  return problemFromDict({
    depot,
    customers,
    stations,
    vehicles,
    road_factor: 1.22,
    coord_mode: 'latlon',
    hazards,
    physics_params: {
      ...DEFAULT_PHYSICS_PARAMS,
      ambient_temp_c: -6.0,
      wind_headwind_kmh: 22.0,
      mass_empty_kg: 5800,
      payload_kg: 2600,
      cd: 0.48,
      frontal_area_m2: 6.4,
      regen_power_kw: 140,
    },
  });
}

export function makeEurasiaCorridorInstance() {
  const depot = {
    id: 'D_MUC',
    name: 'Munich Logistics Hub',
    lat: 48.1351,
    lon: 11.5820,
    kind: 'depot',
    ready_time: 0,
    due_time: 20160,
    elevation_m: 519,
  };

  const customers = [
    { id: 'C_REG', name: 'Regensburg Plant', lat: 49.0134, lon: 12.1016, kind: 'customer', demand: 18, ready_time: 60, due_time: 3600, service_minutes: 30, elevation_m: 337, allowed_modes: ['ev_truck'] },
    { id: 'C_PRG', name: 'Prague Distribution', lat: 50.0755, lon: 14.4378, kind: 'customer', demand: 22, ready_time: 180, due_time: 6000, service_minutes: 35, elevation_m: 235, allowed_modes: ['ev_truck'] },
    { id: 'C_WAW', name: 'Warsaw Hub', lat: 52.2297, lon: 21.0122, kind: 'customer', demand: 28, ready_time: 300, due_time: 2600, service_minutes: 45, elevation_m: 110, allowed_modes: ['ice_truck'] },
    { id: 'C_MSQ', name: 'Minsk Terminal', lat: 53.9006, lon: 27.5590, kind: 'customer', demand: 24, ready_time: 500, due_time: 4000, service_minutes: 45, elevation_m: 220, allowed_modes: ['ice_truck'] },
    { id: 'C_NQZ', name: 'Astana Freight', lat: 51.1694, lon: 71.4491, kind: 'customer', demand: 26, ready_time: 1200, due_time: 8500, service_minutes: 50, elevation_m: 347, allowed_modes: ['ice_truck'] },
    { id: 'C_ALA', name: 'Almaty Cross-Dock', lat: 43.2220, lon: 76.8512, kind: 'customer', demand: 24, ready_time: 1800, due_time: 11000, service_minutes: 50, elevation_m: 800, allowed_modes: ['ice_truck'] },
    { id: 'C_URC', name: 'Urumqi Silk Road Gate', lat: 43.8256, lon: 87.6168, kind: 'customer', demand: 28, ready_time: 2400, due_time: 13500, service_minutes: 60, elevation_m: 800, allowed_modes: ['ice_truck'] },
    { id: 'C_AIR_NQZ', name: 'Astana Air Cargo Priority', lat: 51.0222, lon: 71.4669, kind: 'customer', airport: true, required_mode: 'cargo_plane', demand: 18, ready_time: 180, due_time: 10000, service_minutes: 30, turnaround_minutes: 60, elevation_m: 355 },
    { id: 'C_AIR_PVG', name: 'Shanghai Pudong Air Cargo', lat: 31.1443, lon: 121.8083, kind: 'customer', airport: true, required_mode: 'cargo_plane', demand: 26, ready_time: 360, due_time: 12000, service_minutes: 30, turnaround_minutes: 60, elevation_m: 4 },
    { id: 'C_DRN_MUC', name: 'Munich Med-Lab (Last Mile)', lat: 48.1900, lon: 11.6750, kind: 'customer', required_mode: 'drone', demand: 3, ready_time: 15, due_time: 900, service_minutes: 6, elevation_m: 505 },
    { id: 'C_DRN_PVG', name: 'Shanghai Bund Parcel (Last Mile)', lat: 31.2304, lon: 121.4737, kind: 'customer', required_mode: 'drone', demand: 3, ready_time: 20, due_time: 900, service_minutes: 6, elevation_m: 12 },
  ];

  const stations = [
    { id: 'S_ING', name: 'Ingolstadt HPC', lat: 48.7665, lon: 11.4257, kind: 'station', ready_time: 0, due_time: 20160, charging_power_kw: 350, elevation_m: 374 },
    { id: 'S_PIL', name: 'Pilsen HPC', lat: 49.7384, lon: 13.3736, kind: 'station', ready_time: 0, due_time: 20160, charging_power_kw: 350, elevation_m: 310 },
    { id: 'F_WRO', name: 'Wroclaw Diesel', lat: 51.1079, lon: 17.0385, kind: 'fuel_station', ready_time: 0, due_time: 20160, refuel_rate_lpm: 95, elevation_m: 120 },
    { id: 'F_BRS', name: 'Brest Diesel', lat: 52.0976, lon: 23.7341, kind: 'fuel_station', ready_time: 0, due_time: 20160, refuel_rate_lpm: 95, elevation_m: 145 },
    { id: 'F_SMO', name: 'Smolensk Diesel', lat: 54.7818, lon: 32.0401, kind: 'fuel_station', ready_time: 0, due_time: 20160, refuel_rate_lpm: 95, elevation_m: 240 },
    { id: 'F_SAM', name: 'Samara Diesel', lat: 53.2001, lon: 50.1500, kind: 'fuel_station', ready_time: 0, due_time: 20160, refuel_rate_lpm: 95, elevation_m: 115 },
    { id: 'F_AKT', name: 'Aktobe Diesel', lat: 50.2839, lon: 57.1670, kind: 'fuel_station', ready_time: 0, due_time: 20160, refuel_rate_lpm: 95, elevation_m: 225 },
    { id: 'F_KAR', name: 'Karaganda Diesel', lat: 49.8047, lon: 73.1094, kind: 'fuel_station', ready_time: 0, due_time: 20160, refuel_rate_lpm: 95, elevation_m: 550 },
    { id: 'F_KHO', name: 'Khorgos Tian Shan Pass', lat: 44.2130, lon: 80.4090, kind: 'fuel_station', ready_time: 0, due_time: 20160, refuel_rate_lpm: 95, elevation_m: 2100 },
    { id: 'MUC_AIR', name: 'Munich Cargo Airport (MUC)', lat: 48.3537, lon: 11.7750, kind: 'airport', airport: true, ready_time: 0, due_time: 20160, refuel_rate_lpm: 2200, turnaround_minutes: 60, elevation_m: 453 },
    { id: 'WAW_AIR', name: 'Warsaw Chopin Cargo (WAW)', lat: 52.1657, lon: 20.9671, kind: 'airport', airport: true, ready_time: 0, due_time: 20160, refuel_rate_lpm: 2200, turnaround_minutes: 60, elevation_m: 110 },
    { id: 'NQZ_AIR', name: 'Astana Intl Cargo (NQZ)', lat: 51.0222, lon: 71.4669, kind: 'airport', airport: true, ready_time: 0, due_time: 20160, refuel_rate_lpm: 2200, turnaround_minutes: 60, elevation_m: 355 },
    { id: 'URC_AIR', name: 'Urumqi Diwopu Cargo (URC)', lat: 43.9071, lon: 87.4742, kind: 'airport', airport: true, ready_time: 0, due_time: 20160, refuel_rate_lpm: 2200, turnaround_minutes: 60, elevation_m: 648 },
    { id: 'PVG_AIR', name: 'Shanghai Pudong Cargo (PVG)', lat: 31.1443, lon: 121.8083, kind: 'airport', airport: true, ready_time: 0, due_time: 20160, refuel_rate_lpm: 2200, turnaround_minutes: 60, elevation_m: 4 },
    { id: 'HUB_MUC', name: 'Munich Micro-Hub', lat: 48.1351, lon: 11.5820, kind: 'drone_hub', ready_time: 0, due_time: 20160, swap_minutes: 3.0, elevation_m: 519 },
    { id: 'HUB_PVG', name: 'Shanghai Micro-Hub', lat: 31.1950, lon: 121.5600, kind: 'drone_hub', ready_time: 0, due_time: 20160, swap_minutes: 3.0, elevation_m: 8 },
  ];

  const vehicles = [
    { id: 'EV_EUR_1', mode: 'ev_truck', capacity: 60, battery_kwh: 520, initial_charge_kwh: 460, reserve_kwh: 35, consumption_kwh_per_km: 0.95, speed_kmph: 84, max_route_minutes: 20160, fixed_cost_km: 40, energy_load_factor: 0.14, charging_curve: DEFAULT_CC_CV_CURVE },
    { id: 'ICE_SILK_1', mode: 'ice_truck', capacity: 180, fuel_liters: 1150, initial_fuel_liters: 1150, reserve_fuel_liters: 80, fuel_l_per_100km: 31.0, refuel_rate_lpm: 95, co2_kg_per_liter: 2.68, fuel_type: 'diesel', speed_kmph: 74, max_route_minutes: 20160, fixed_cost_km: 80, energy_load_factor: 0.18 },
    { id: 'AIR_MUC_1', mode: 'cargo_plane', home_node_id: 'MUC_AIR', capacity: 60, fuel_liters: 58000, initial_fuel_liters: 58000, reserve_fuel_liters: 6000, cruise_speed_kmph: 830, jet_fuel_l_per_km: 3.1, climb_burn_liters: 180, descent_burn_liters: 90, cruise_altitude_m: 10670, turnaround_minutes: 60, refuel_rate_lpm: 2200, co2_kg_per_liter: 2.52, jet_stream_kmh: 72, max_range_km: 8600, max_route_minutes: 20160, fixed_cost_km: 200 },
    { id: 'AIR_MUC_2', mode: 'cargo_plane', home_node_id: 'MUC_AIR', capacity: 60, fuel_liters: 58000, initial_fuel_liters: 58000, reserve_fuel_liters: 6000, cruise_speed_kmph: 815, jet_fuel_l_per_km: 3.0, climb_burn_liters: 175, descent_burn_liters: 85, cruise_altitude_m: 10060, turnaround_minutes: 60, refuel_rate_lpm: 2200, co2_kg_per_liter: 2.52, jet_stream_kmh: 72, max_range_km: 8600, max_route_minutes: 20160, fixed_cost_km: 200 },
    { id: 'DRN_MUC_1', mode: 'drone', home_node_id: 'HUB_MUC', capacity: 8, battery_kwh: 4.5, initial_charge_kwh: 4.5, reserve_kwh: 0.5, consumption_kwh_per_km: 0.085, speed_kmph: 68, max_range_km: 35, max_wind_severity: 0.55, swap_minutes: 3.0, cruise_altitude_m: 150, max_route_minutes: 20160, fixed_cost_km: 15 },
    { id: 'DRN_PVG_1', mode: 'drone', home_node_id: 'HUB_PVG', capacity: 8, battery_kwh: 4.5, initial_charge_kwh: 4.5, reserve_kwh: 0.5, consumption_kwh_per_km: 0.085, speed_kmph: 68, max_range_km: 35, max_wind_severity: 0.55, swap_minutes: 3.0, cruise_altitude_m: 210, max_route_minutes: 20160, fixed_cost_km: 15 },
  ];

  const hazards = {
    zones: [
      { id: 'Z_SIBERIA_BLIZZARD', lat: 56.20, lon: 66.50, radius_km: 480.0, speed_mult: 0.40, energy_mult: 1.35, label: 'Siberian Winter Cyclone' },
      { id: 'Z_TIAN_SHAN', lat: 43.90, lon: 82.80, radius_km: 160.0, speed_mult: 0.72, energy_mult: 1.24, label: 'Tian Shan Mountain Gale' },
    ],
    barriers: [],
    disabled_stations: [],
  };

  return problemFromDict({
    depot,
    customers,
    stations,
    vehicles,
    road_factor: 1.16,
    coord_mode: 'latlon',
    hazards,
    physics_params: {
      ...DEFAULT_PHYSICS_PARAMS,
      ambient_temp_c: -18.0,
      wind_headwind_kmh: 28.0,
      mass_empty_kg: 6800,
      payload_kg: 3200,
      cd: 0.46,
      frontal_area_m2: 6.8,
      regen_power_kw: 150,
    },
  });
}

/**
 * Cooperative Intermodal Transshipment & Tandem Drone-Truck preset:
 * Cargo Plane (Munich MUC -> Prague PRG transfer_hub)
 *   -> EV Truck (PRG transfer_hub -> Prague City Rendezvous C_PRG_HUB)
 *   -> Tandem Drone (launched from C_PRG_HUB -> last-mile customer C_PRG_LM -> recovered at C_PRG_HUB).
 */
export function makeIntermodalTandemInstance() {
  const depot = { id: 'MUC_HUB', name: 'Munich Air-Cargo Origin', lat: 48.3537, lon: 11.7750, kind: 'depot', ready_time: 0, due_time: 2400, elevation_m: 453 };
  const customers = [
    {
      id: 'C_PRG_AIR_DROP',
      name: 'Prague Air-Cargo Transfer Dock',
      lat: 50.1008,
      lon: 14.2600,
      kind: 'customer',
      airport: true,
      required_mode: 'cargo_plane',
      demand: 20,
      ready_time: 30,
      due_time: 600,
      service_minutes: 15,
      turnaround_minutes: 30,
      elevation_m: 380,
    },
    {
      id: 'C_PRG_RV',
      name: 'Prague City Truck Rendezvous',
      lat: 50.0755,
      lon: 14.4378,
      kind: 'customer',
      required_mode: 'ev_truck',
      demand: 16,
      ready_time: 120,
      due_time: 1200,
      service_minutes: 18,
      elevation_m: 235,
    },
    {
      id: 'C_PRG_LM',
      name: 'Prague Castle Med-Clinic (Drone)',
      lat: 50.0909,
      lon: 14.4005,
      kind: 'customer',
      required_mode: 'drone',
      demand: 3,
      ready_time: 120,
      due_time: 1500,
      service_minutes: 5,
      elevation_m: 310,
    },
  ];
  const stations = [
    {
      id: 'HUB_PRG_XFER',
      name: 'Prague Intermodal Transfer Hub',
      lat: 50.1008,
      lon: 14.2600,
      kind: 'transfer_hub',
      ready_time: 0,
      due_time: 2400,
      charging_power_kw: 250,
      refuel_rate_lpm: 2000,
      turnaround_minutes: 30,
      transfer_minutes: 25,
      swap_minutes: 3,
      elevation_m: 380,
    },
    {
      id: 'S_PRG_HPC',
      name: 'Prague Ring HPC',
      lat: 50.0400,
      lon: 14.3400,
      kind: 'station',
      ready_time: 0,
      due_time: 2400,
      charging_power_kw: 250,
      elevation_m: 290,
    },
  ];
  const vehicles = [
    {
      id: 'AIR_MUC_PRG',
      mode: 'cargo_plane',
      home_node_id: 'MUC_HUB',
      capacity: 40,
      fuel_liters: 18000,
      initial_fuel_liters: 18000,
      reserve_fuel_liters: 2000,
      cruise_speed_kmph: 780,
      jet_fuel_l_per_km: 2.8,
      climb_burn_liters: 120,
      descent_burn_liters: 60,
      cruise_altitude_m: 9450,
      turnaround_minutes: 30,
      refuel_rate_lpm: 2000,
      co2_kg_per_liter: 2.52,
      jet_stream_kmh: 45,
      max_range_km: 3000,
      max_route_minutes: 2400,
      fixed_cost_km: 120,
    },
    {
      id: 'EV_PRG_1',
      mode: 'ev_truck',
      home_node_id: 'HUB_PRG_XFER',
      capacity: 40,
      battery_kwh: 180,
      initial_charge_kwh: 165,
      reserve_kwh: 15,
      consumption_kwh_per_km: 0.78,
      speed_kmph: 62,
      max_route_minutes: 2400,
      fixed_cost_km: 35,
      energy_load_factor: 0.12,
      charging_curve: DEFAULT_CC_CV_CURVE,
    },
    {
      id: 'DRN_TANDEM_1',
      mode: 'drone',
      home_node_id: 'C_PRG_RV',
      carrier_vehicle_id: 'EV_PRG_1',
      capacity: 6,
      battery_kwh: 4.5,
      initial_charge_kwh: 4.5,
      reserve_kwh: 0.5,
      consumption_kwh_per_km: 0.08,
      speed_kmph: 64,
      max_range_km: 25,
      max_wind_severity: 0.55,
      swap_minutes: 3,
      cruise_altitude_m: 150,
      max_route_minutes: 2400,
      fixed_cost_km: 10,
    },
  ];
  const intermodal_links = [
    {
      id: 'XFER_MUC_PRG',
      type: 'transfer',
      inbound_vehicle_id: 'AIR_MUC_PRG',
      inbound_node_id: 'C_PRG_AIR_DROP',
      outbound_vehicle_id: 'EV_PRG_1',
      outbound_node_id: 'HUB_PRG_XFER',
      transfer_node_id: 'HUB_PRG_XFER',
      transfer_minutes: 25,
      label: 'Cargo Plane → EV Truck (PRG)',
    },
    {
      id: 'TANDEM_PRG_1',
      type: 'tandem_drone',
      carrier_vehicle_id: 'EV_PRG_1',
      drone_vehicle_id: 'DRN_TANDEM_1',
      launch_node_id: 'C_PRG_RV',
      recover_node_id: 'C_PRG_RV',
      launch_buffer_minutes: 2,
      label: 'EV Truck ⇄ Tandem Drone (Prague)',
    },
  ];

  return problemFromDict({
    depot,
    customers,
    stations,
    vehicles,
    intermodal_links,
    road_factor: 1.18,
    coord_mode: 'latlon',
    hazards: { zones: [], barriers: [], disabled_stations: [] },
    physics_params: {
      ...DEFAULT_PHYSICS_PARAMS,
      ambient_temp_c: 4.0,
      wind_headwind_kmh: 10.0,
    },
  });
}

export function getPresetScenarios() {
  const demoPath = path.join(REPO_ROOT, 'examples', 'evrptw_demo.json');
  const demoRaw = JSON.parse(fs.readFileSync(demoPath, 'utf-8'));
  demoRaw.hazards = { zones: [], barriers: [], disabled_stations: [] };
  const demoProblem = problemFromDict(demoRaw);

  return {
    eurasia_corridor: {
      id: 'eurasia_corridor',
      name: 'Munich -> Shanghai Multi-Modal (Eurasia)',
      description: 'Transcontinental Germany-to-China corridor with EV trucks, ICE diesel trucks (zero cold derate), cargo jets (FL310-FL390), last-mile drones (120m-400m), -18°C Siberian winter, and Tian Shan pass.',
      problem: makeEurasiaCorridorInstance(),
      defaultIterations: 120,
    },
    intermodal_tandem_eu: {
      id: 'intermodal_tandem_eu',
      name: 'Intermodal Tandem Hub (MUC -> PRG)',
      description: 'Cooperative 3-leg shipment: cargo aircraft to Prague transfer_hub -> EV truck -> tandem drone launched & recovered at city rendezvous with strict precedence auditing.',
      problem: makeIntermodalTandemInstance(),
      defaultIterations: 80,
    },
    bavaria_alps_geo: {
      id: 'bavaria_alps_geo',
      name: 'Munich -> Bavarian Alps (Real Geo)',
      description: 'Live Lat/Lon corridor with Haversine/OSRM routing, -4°C cold derate, headwind, alpine grades, snow squall, and avalanche pass closure.',
      problem: makeBavariaAlpsGeoInstance(),
      defaultIterations: 150,
    },
    carpathians_corridor_geo: {
      id: 'carpathians_corridor_geo',
      name: 'Bucharest -> Carpathians (Real Geo)',
      description: 'Live Lat/Lon mountain pass corridor with -6°C cold derate, Prahova blizzard, and S_COM station outage.',
      problem: makeCarpathiansGeoInstance(),
      defaultIterations: 150,
    },
    demo_6: {
      id: 'demo_6',
      name: 'Demo Fleet (6 Customers)',
      description: 'Embedded examples/evrptw_demo.json instance (2 EVs, 3 chargers, road factor 1.15).',
      problem: demoProblem,
      defaultIterations: 120,
    },
    schneider_c20: {
      id: 'schneider_c20',
      name: 'Schneider Clustered C20',
      description: 'Clustered C-family synthetic instance with 20 customers, 4 fast chargers, tight windows.',
      problem: makeSyntheticSchneiderInstance({ name: 'c101_20', nCustomers: 20, nStations: 4, clustered: true, seed: 2026 }),
      defaultIterations: 180,
    },
    alpine_terrain_24: {
      id: 'alpine_terrain_24',
      name: 'Alpine Terrain & Hazards (24c)',
      description: 'Elevation grade + regen braking, CC-CV taper, storm slowdown zone, closed pass barrier, and 1 station outage.',
      problem: makeSyntheticSchneiderInstance({ name: 'rc_alpine_24', nCustomers: 24, nStations: 5, clustered: true, seed: 404, nonlinearCharging: true, terrain: true }),
      defaultIterations: 180,
    },
    schneider_r25: {
      id: 'schneider_r25',
      name: 'Random Tight-TW R25',
      description: 'Dispersed R-family instance (25 customers, 5 stations, nonlinear CC-CV charging).',
      problem: makeSyntheticSchneiderInstance({ name: 'r101_25', nCustomers: 25, nStations: 5, clustered: false, seed: 303, nonlinearCharging: true }),
      defaultIterations: 180,
    },
    scale_50: {
      id: 'scale_50',
      name: 'Scale Stress Test (50c)',
      description: 'High-density 50-customer fleet with 8 charging stations and load-dependent energy.',
      problem: makeSyntheticSchneiderInstance({ name: 'rc_scale_50', nCustomers: 50, nStations: 8, clustered: true, seed: 808, nonlinearCharging: true, terrain: true }),
      defaultIterations: 100,
    },
  };
}
