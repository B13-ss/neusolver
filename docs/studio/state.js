export const ROUTE_COLORS = ['#10B981', '#F97316', '#38BDF8', '#A78BFA', '#F43F5E', '#EAB308', '#14B8A6', '#60A5FA'];

export const MODE_META = {
  ev_truck:    { color: '#10B981', label: 'EV',    icon: '🚚', dash: null,   canvasDash: [] },
  ice_truck:   { color: '#F97316', label: 'ICE',   icon: '🚛', dash: null,   canvasDash: [] },
  cargo_plane: { color: '#38BDF8', label: 'AIR',   icon: '✈️', dash: '8 6',  canvasDash: [9, 6] },
  drone:       { color: '#A78BFA', label: 'DRONE', icon: '🚁', dash: '3 5',  canvasDash: [3, 4] },
};

export const BASEMAPS = {
  dark: {
    url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
    attr: '&copy; OpenStreetMap contributors',
    maxZoom: 19,
    className: 'ns-tiles-dark',
  },
  light: {
    url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
    attr: '&copy; OpenStreetMap contributors',
    maxZoom: 19,
    className: 'ns-tiles-light',
  },
  sat: {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    attr: 'Tiles &copy; Esri',
    maxZoom: 18,
    className: '',
  },
  topo: {
    url: 'https://a.tile.opentopomap.org/{z}/{x}/{y}.png',
    attr: '&copy; OpenStreetMap &copy; OpenTopoMap',
    maxZoom: 17,
    className: '',
  },
  osm: {
    url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
    attr: '&copy; OpenStreetMap contributors',
    maxZoom: 19,
    className: '',
  },
};

export const MILP_PRESETS = {
  readme: { sense: 'max', objective: [3, 2], constraints: [{ coeffs: [2, 1], sense: '<=', rhs: 2 }] },
  knapsack: { sense: 'max', objective: [14, 10, 18, 9, 12, 7], constraints: [{ coeffs: [5, 3, 6, 3, 4, 2], sense: '<=', rhs: 13 }] },
  setcover: {
    sense: 'min',
    objective: [45, 50, 42, 58, 48, 39, 55],
    constraints: [
      { coeffs: [1, 1, 0, 1, 0, 0, 0], sense: '>=', rhs: 1 },
      { coeffs: [0, 1, 1, 0, 1, 0, 0], sense: '>=', rhs: 1 },
      { coeffs: [1, 0, 0, 0, 1, 1, 0], sense: '>=', rhs: 1 },
      { coeffs: [0, 0, 1, 1, 0, 1, 1], sense: '>=', rhs: 1 },
    ],
  },
};

export const state = {
  view: 'workbench',
  leftOpen: typeof window !== 'undefined' ? window.innerWidth >= 1024 : true,
  leftTab: 'missions',
  opsMode: 'collapsed',
  opsTab: 'manifest',
  presets: [],
  worldCities: [],
  activePresetId: 'eurasia_corridor',
  viewMode: 'canvas',
  basemap: 'dark',
  leafletMap: null,
  leafletTileLayer: null,
  leafletLayers: null,
  leafletVehicleLayer: null,
  leafletVehicleMarkers: new Map(),
  problem: null,
  result: null,
  previousResult: null,
  guidance: null,
  tool: 'inspect',
  barrierStart: null,
  selectedNodeId: null,
  selectedVehicleId: null,
  highlightVehicleId: null,
  hoverNodeId: null,
  fleetFilterKind: 'all',
  fleetSearch: '',
  missionSearch: '',
  missionFilter: 'all',
  isDirty: false,
  followVehicleId: null,
  lastCanvasVehicleRects: [],
  layers: {
    ev_truck: true,
    ice_truck: true,
    cargo_plane: true,
    drone: true,
    chargers: true,
    fuel: true,
    hubs: true,
    nfz: true,
    storms: true,
    heatmap: true,
    contours: false,
  },
  sim: {
    playing: false,
    timeMin: 0,
    maxTimeMin: 60,
    speed: 30,
    rafId: null,
    lastFrameMs: 0,
  },
  builder: {
    originId: 'TN_TUN',
    destId: 'JP_TYO',
    extraStops: 6,
    evCount: 2,
    iceCount: 1,
    airCount: 1,
    droneCount: 2,
    seed: 2026,
    includeHazards: true,
  },
  activeCancel: null,
  liveConvergence: [],
  charts: {},
  benchData: null,
  priorMode: 'weight',
  milp: {
    sense: 'max',
    objective: [3, 2],
    constraints: [{ coeffs: [2, 1], sense: '<=', rhs: 2 }],
  },
  activeApiIdx: 0,
};

export const el = (id) => document.getElementById(id);

export function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

export function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

let toastTimer = null;
export function toast(msg) {
  const t = el('toast');
  if (!t) return;
  t.textContent = msg;
  t.classList.remove('opacity-0');
  t.classList.add('opacity-100');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    t.classList.remove('opacity-100');
    t.classList.add('opacity-0');
  }, 2600);
}

const EARTH_RADIUS_KM = 6371.0088;
export function projectLatLon(lat, lon, lat0, lon0) {
  const toRad = Math.PI / 180;
  return {
    x: Math.round(((lon - lon0) * toRad * EARTH_RADIUS_KM * Math.cos(lat0 * toRad)) * 1000) / 1000,
    y: Math.round(((lat - lat0) * toRad * EARTH_RADIUS_KM) * 1000) / 1000,
  };
}

export function computeUsableBatteryPct(tempC) {
  const deficit = Math.max(0, 5.0 - tempC);
  return Math.max(0.5, Math.min(1.0, 1.0 - deficit * 0.01));
}

export function isGeoProblem(p = state.problem) {
  return !!(p && p.depot && Number.isFinite(p.depot.lat) && Number.isFinite(p.depot.lon));
}

export function getAllNodes(p = state.problem) {
  if (!p) return [];
  return [
    { ...p.depot, kind: 'depot' },
    ...(p.stations ?? []).map((s) => ({ ...s, kind: s.kind ?? 'station' })),
    ...(p.customers ?? []).map((c) => ({ ...c, kind: 'customer' })),
  ];
}

export function getRouteStyle(route, idx) {
  const m = route?.mode ?? 'ev_truck';
  const meta = MODE_META[m];
  if (meta && Object.keys(state.result?.metadata?.fleet_modes ?? {}).length > 1) {
    return { color: meta.color, dash: meta.dash, canvasDash: meta.canvasDash, label: meta.label, icon: meta.icon };
  }
  return {
    color: meta && m !== 'ev_truck' ? meta.color : ROUTE_COLORS[idx % ROUTE_COLORS.length],
    dash: meta?.dash ?? null,
    canvasDash: meta?.canvasDash ?? [],
    label: meta?.label ?? 'EV',
    icon: meta?.icon ?? '🚚',
  };
}

export function formatAltDisplay(altM, mode) {
  if (!Number.isFinite(altM)) return '—';
  if (mode === 'cargo_plane') return `FL${Math.round((altM * 3.28084) / 100)} (${Math.round(altM)} m)`;
  return `${Math.round(altM)} m`;
}

export function getApiEndpoints() {
  return [
    { method: 'GET', path: '/health', desc: 'Backend capability & readiness report (v2.0.0)' },
    { method: 'GET', path: '/v1/world_catalog', desc: 'Global cities & hubs catalog (Tunisia, Japan, Europe, MENA, Americas)' },
    {
      method: 'POST',
      path: '/v1/scenarios/generate',
      desc: 'Generate a solvable corridor problem for ANY origin & destination',
      body: { origin: 'TN_TUN', destination: 'JP_TYO', extraStops: 6, fleetCounts: { ev_truck: 2, ice_truck: 1, cargo_plane: 1, drone: 2 }, seed: 2026, includeHazards: true },
    },
    { method: 'GET', path: '/v1/presets', desc: 'Eurasia, intermodal tandem, real-geo & synthetic presets' },
    { method: 'GET', path: '/v1/demo?n_customers=12&iterations=40&terrain=true', desc: 'Synthetic terrain + CC-CV demo solve & audit' },
    { method: 'GET', path: '/v1/benchmarks', desc: 'Historical audit CSVs & bandit priors' },
    {
      method: 'POST',
      path: '/v1/routing/resolve',
      desc: 'OSRM road matrix + polylines (Haversine fallback)',
      dynamicBody: () => ({ problem: state.problem, routing_provider: el('chkOsrm')?.checked ? 'osrm' : 'haversine', include_polylines: true }),
    },
    {
      method: 'POST',
      path: '/v1/airspace/check',
      desc: '4D spatiotemporal airspace conflict check/resolve',
      dynamicBody: () => ({ problem: state.problem, routes: state.result?.routes ?? {}, resolve: true }),
    },
    {
      method: 'POST',
      path: '/v1/terrain_physics',
      desc: 'Longitudinal edge matrices + FIFO check',
      body: { dist_km: [[0, 14.5, 22.0], [14.5, 0, 12.0], [22.0, 12.0, 0]], base_speed_kmph: 75, elev_m: [519, 708, 913], ambient_temp_c: -4, wind_headwind_kmh: 18, storm_zones: [[0, 1, 0.45]], blocked_edges: [[0, 2]], speed_profile: [[0, 75], [480, 42], [720, 70], [1440, 75]] },
    },
    {
      method: 'POST',
      path: '/v1/neuro_guidance',
      desc: 'MC uncertainty, CVaR, OU/W1 & Pareto frontier',
      dynamicBody: () => ({ problem: state.problem, ambient_temp_c: Number(el('tempRange')?.value ?? 20), wind_headwind_kmh: Number(el('windRange')?.value ?? 0), risk_aversion: Number(el('riskRange')?.value ?? 0), n_ensemble: 12, n_scenarios: 48, n_keep_scenarios: 4 }),
    },
    {
      method: 'POST',
      path: '/v1/solve_milp',
      desc: 'Exact Branch-and-Bound binary MILP',
      body: { objective: [12, 9, 15, 7, 11], sense: 'max', constraints: [{ coeffs: [4, 3, 5, 2, 4], sense: '<=', rhs: 10 }], vtypes: ['B', 'B', 'B', 'B', 'B'] },
    },
    {
      method: 'POST',
      path: '/v1/solve_evrp',
      desc: 'Full v2.0.0 multi-modal solve + telemetry + honest status',
      dynamicBody: () => ({
        problem: state.problem,
        iterations: Number(el('iterRange')?.value ?? 120),
        seed: Number(el('seedInput')?.value ?? 2026),
        max_runtime_ms: Number(el('maxRuntimeRange')?.value ?? 8000),
        neural_weight: Number(el('nwRange')?.value ?? 0.35),
        bandit_mode: el('banditSelect')?.value ?? 'ucb1',
        acceptance: el('acceptSelect')?.value ?? 'rrt',
        use_terrain: el('chkTerrain')?.checked ?? true,
        use_bandit_priors: el('chkPriors')?.checked ?? true,
        use_set_partitioning: el('chkSp')?.checked ?? true,
        use_longitudinal_physics: el('chkLongitudinal')?.checked ?? true,
        use_pareto_guidance: el('chkPareto')?.checked ?? true,
        routing_provider: el('chkOsrm')?.checked ? 'osrm' : 'haversine',
        ambient_temp_c: Number(el('tempRange')?.value ?? 20),
        wind_headwind_kmh: Number(el('windRange')?.value ?? 0),
        risk_aversion: Number(el('riskRange')?.value ?? 0),
      }),
    },
    {
      method: 'POST',
      path: '/v1/audit',
      desc: 'Independent multi-modal, intermodal & 4D audit',
      dynamicBody: () => ({
        problem: state.problem,
        result: state.result ?? { routes: {}, unassigned_customers: (state.problem?.customers ?? []).map((c) => c.id) },
        use_terrain: el('chkTerrain')?.checked ?? true,
        use_longitudinal_physics: el('chkLongitudinal')?.checked ?? true,
        ambient_temp_c: Number(el('tempRange')?.value ?? 20),
        wind_headwind_kmh: Number(el('windRange')?.value ?? 0),
      }),
    },
  ];
}

export function exportCsvManifest(routeId, route) {
  if (!route) return;
  const isFuel = route.mode === 'ice_truck' || route.mode === 'cargo_plane';
  const headers = ['seq', 'node_id', 'kind', 'sync_role', 'arrival_min', 'departure_min', 'hold_minutes', isFuel ? 'fuel_arr_l' : 'soc_arr_kwh', isFuel ? 'fuel_dep_l' : 'soc_dep_kwh', 'load_after', 'altitude_m', 'elevation_m'];
  const rows = (route.events ?? []).map((ev, i) => [
    i,
    ev.node_id,
    ev.kind,
    ev.sync_role ?? '',
    Number(ev.arrival_min ?? 0).toFixed(2),
    Number(ev.departure_min ?? 0).toFixed(2),
    ev.hold_minutes ?? 0,
    Number(ev.battery_arrival_kwh ?? 0).toFixed(2),
    Number(ev.battery_departure_kwh ?? 0).toFixed(2),
    Number(ev.load_after ?? 0).toFixed(2),
    ev.altitude_m ?? '',
    Number(ev.elevation_m ?? 0).toFixed(1),
  ].join(','));
  const blob = new Blob([[headers.join(','), ...rows].join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `neusolver-${routeId}-manifest.csv`;
  a.click();
  URL.revokeObjectURL(url);
  toast(`Exported ${routeId} CSV manifest`);
}
