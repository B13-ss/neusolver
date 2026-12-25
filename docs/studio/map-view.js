import {
  BASEMAPS,
  MODE_META,
  state,
  el,
  escapeHtml,
  toast,
  isGeoProblem,
  getAllNodes,
  getRouteStyle,
  formatAltDisplay,
  projectLatLon,
} from './state.js';
import {
  computeCurvedGeoArc,
  computeMarkerSpreadOffsets,
  getFleetStateAtTime,
  getVehicleStateAtTime,
} from './simulation.js';

const _markerCache = new Map();
let _openInspectorKind = null;
let _openInspectorId = null;

let _callbacks = {
  onScenarioChange: () => {},
  onNodeSelected: () => {},
  onRouteSelected: () => {},
};

export function configureMapCallbacks(cbs) {
  _callbacks = { ..._callbacks, ...cbs };
}

function tLabel(key, fallback) {
  const v = window.NeuI18n?.t?.(key);
  return v && v !== key ? v : fallback;
}

function segAngleDeg(p1, p2) {
  const midLatRad = (((p1[0] + p2[0]) / 2) * Math.PI) / 180;
  const dy = p2[0] - p1[0];
  const dx = (p2[1] - p1[1]) * Math.cos(midLatRad);
  return (Math.atan2(dx, dy) * 180) / Math.PI;
}

function arrowIcon(angleDeg, color, size = 14) {
  return window.L.divIcon({
    html: `<svg width="${size}" height="${size}" viewBox="0 0 14 14" style="transform:rotate(${angleDeg}deg);display:block;filter:drop-shadow(0 1px 3px rgba(0,0,0,0.75))"><path d="M7 1L12 12L7 9.2L2 12Z" fill="${color}" stroke="#090d16" stroke-width="0.9"/></svg>`,
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
  });
}

function gatherTandemNodeRoles() {
  const roles = {};
  for (const link of state.problem?.intermodal_links ?? []) {
    if (link.type !== 'tandem_drone') continue;
    if (link.launch_node_id) {
      roles[link.launch_node_id] = roles[link.launch_node_id] || new Set();
      roles[link.launch_node_id].add('drone_launch');
    }
    if (link.recover_node_id) {
      roles[link.recover_node_id] = roles[link.recover_node_id] || new Set();
      roles[link.recover_node_id].add('drone_recover');
    }
  }
  for (const r of Object.values(state.result?.routes ?? {})) {
    for (const ev of r.events ?? []) {
      if (ev.sync_role === 'drone_launch' || ev.sync_role === 'drone_recover') {
        roles[ev.node_id] = roles[ev.node_id] || new Set();
        roles[ev.node_id].add(ev.sync_role);
      }
    }
  }
  return roles;
}

function gatherNodeEventsMap() {
  const map = {};
  for (const [vid, r] of Object.entries(state.result?.routes ?? {})) {
    for (const ev of r.events ?? []) {
      map[ev.node_id] = map[ev.node_id] || [];
      map[ev.node_id].push({ vid, mode: r.mode ?? 'ev_truck', ev });
    }
  }
  return map;
}

function getViolationsFor(targetId) {
  const list = state.result?.audit?.violations ?? state.result?.audit_violations ?? [];
  if (!targetId) return [];
  const re = new RegExp(`(^|[^A-Za-z0-9_])${String(targetId).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}([^A-Za-z0-9_]|$)`);
  return list.filter((v) => re.test(String(v)));
}

export function syncBasemapButtons() {
  document.querySelectorAll('.basemap-btn').forEach((b) => {
    const active = state.viewMode === 'map' && b.dataset.basemap === state.basemap;
    b.className = active
      ? 'basemap-btn map-touch-btn px-2.5 rounded-md bg-sky-400 text-slate-950 text-[11px] font-bold cursor-pointer'
      : 'basemap-btn map-touch-btn px-2.5 rounded-md text-slate-300 hover:text-white hover:bg-slate-800 text-[11px] font-medium cursor-pointer';
  });
  const canBtn = el('modeCanvasBtn');
  if (canBtn) {
    canBtn.className = state.viewMode === 'canvas'
      ? 'map-touch-btn px-2.5 rounded-md bg-sky-400 text-slate-950 text-[11px] font-bold cursor-pointer'
      : 'map-touch-btn px-2.5 rounded-md text-slate-300 hover:text-white hover:bg-slate-800 text-[11px] font-medium cursor-pointer';
  }
}

export function setViewMode(mode, fitBounds = true) {
  const canUseLeaflet = typeof window.L !== 'undefined' && isGeoProblem();
  if (mode === 'map' && !canUseLeaflet) {
    if (typeof window.L === 'undefined') toast('Leaflet offline — using HiDPI Canvas fallback');
    else toast('Switch to a geo preset for live map tiles');
    mode = 'canvas';
  }
  state.viewMode = mode;
  const mapDiv = el('leafletMap');
  const canvasEl = el('routeCanvas');
  if (!mapDiv || !canvasEl) return;
  if (mode === 'map') {
    mapDiv.classList.remove('hidden');
    canvasEl.classList.add('hidden');
    syncBasemapButtons();
    ensureLeafletMap();
    setTimeout(() => {
      if (state.leafletMap) {
        state.leafletMap.invalidateSize();
        renderLeafletLayer(fitBounds);
      }
    }, 45);
  } else {
    mapDiv.classList.add('hidden');
    canvasEl.classList.remove('hidden');
    syncBasemapButtons();
    requestAnimationFrame(() => drawCanvas());
  }
}

export function renderActiveMap(fitBounds = false) {
  if (state.viewMode === 'map' && typeof window.L !== 'undefined' && isGeoProblem()) {
    ensureLeafletMap();
    state.leafletMap?.invalidateSize();
    renderLeafletLayer(fitBounds);
  } else {
    drawCanvas();
  }
}

export function applyBasemap(key, switchToMap = true) {
  const cfg = BASEMAPS[key] || BASEMAPS.dark;
  state.basemap = key in BASEMAPS ? key : 'dark';
  if (switchToMap && state.viewMode !== 'map') {
    setViewMode('map', false);
  }
  syncBasemapButtons();
  if (!state.leafletMap) return;
  if (state.leafletTileLayer) {
    state.leafletMap.removeLayer(state.leafletTileLayer);
  }
  const tiles = window.L.tileLayer(cfg.url, {
    maxZoom: cfg.maxZoom,
    attribution: cfg.attr,
    className: cfg.className || '',
  });
  let tileErrors = 0;
  tiles.on('tileerror', () => {
    tileErrors++;
    if (tileErrors >= 6 && state.viewMode === 'map') {
      toast('Map tiles unreachable — switching to Canvas fallback');
      setViewMode('canvas', false);
    }
  });
  tiles.addTo(state.leafletMap);
  tiles.bringToBack();
  state.leafletTileLayer = tiles;
}

function ensureLeafletMap() {
  if (state.leafletMap || typeof window.L === 'undefined') return;
  const map = window.L.map('leafletMap', { zoomControl: true, preferCanvas: true }).setView([42, 35], 3);
  state.leafletMap = map;
  state.leafletLayers = window.L.layerGroup().addTo(map);
  state.leafletVehicleLayer = window.L.layerGroup().addTo(map);
  applyBasemap(state.basemap, false);

  const syncZoomClass = () => {
    const box = el('leafletMap');
    if (!box) return;
    if (map.getZoom() >= 10) box.classList.add('leaflet-show-labels');
    else box.classList.remove('leaflet-show-labels');
    box.classList.toggle('leaflet-show-contours', Boolean(state.layers.contours));
  };
  map.on('zoomend', () => {
    syncZoomClass();
    updateSimulationMarkers();
  });
  map.on('dragstart', () => {
    if (state.followVehicleId) {
      state.followVehicleId = null;
      const fBtn = el('inspFollowBtn');
      if (fBtn) {
        fBtn.textContent = 'Follow';
        fBtn.className = 'min-h-[28px] px-2.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 text-[11px] font-semibold text-slate-200 cursor-pointer';
      }
    }
  });
  syncZoomClass();

  map.on('click', (e) => {
    if (!state.problem || !isGeoProblem()) return;
    if (state.tool === 'inspect') {
      clearRouteHighlight();
      closeMapInspector();
      return;
    }
    const { lat, lng } = e.latlng;
    const proj = projectLatLon(lat, lng, state.problem.depot.lat, state.problem.depot.lon);
    handleMapPlacement(proj.x, proj.y, null, lat, lng);
  });
}

export function clearRouteHighlight() {
  state.highlightVehicleId = null;
  el('clearRouteHighlightBtn')?.classList.add('hidden');
  renderActiveMap(false);
}

export function closeMapInspector() {
  state.followVehicleId = null;
  _openInspectorKind = null;
  _openInspectorId = null;
  const drawer = el('mapInspectorDrawer');
  drawer?.classList.remove('open');
  drawer?.parentElement?.classList.remove('inspector-open');
}

export function refreshOpenVehicleInspector() {
  if (_openInspectorKind !== 'vehicle' || !_openInspectorId || !state.problem) return;
  const drawer = el('mapInspectorDrawer');
  if (!drawer?.classList.contains('open')) return;
  const veh = (state.problem.vehicles ?? []).find((v) => v.id === _openInspectorId);
  if (!veh) return;
  const r = state.result?.routes?.[_openInspectorId] ?? null;
  const vs = getVehicleStateAtTime(veh, r, state.problem, state.result, state.sim.timeMin);

  const stEl = el('inspLiveStatus');
  if (stEl) stEl.textContent = vs.status.replace('_', ' ');
  const barEl = el('inspLiveBar');
  if (barEl) {
    barEl.style.width = `${vs.energyPct}%`;
    barEl.style.background = vs.energyPct < 25 ? '#f43f5e' : vs.color;
  }
  const enEl = el('inspLiveEnergy');
  if (enEl) enEl.innerHTML = `${vs.isFuel ? 'Fuel' : 'Battery'}: <strong class="text-slate-100">${vs.energyOrFuel.toFixed(1)} ${vs.energyUnit}</strong> (${vs.energyPct}%)`;
  const prEl = el('inspLiveProgress');
  if (prEl) prEl.textContent = `Progress ${vs.progressPct}%`;
  const posEl = el('inspLiveCoords');
  if (posEl) {
    posEl.textContent = Number.isFinite(vs.lat) && Number.isFinite(vs.lon)
      ? `${vs.lat.toFixed(4)}, ${vs.lon.toFixed(4)}`
      : `(${vs.x.toFixed(1)}, ${vs.y.toFixed(1)})`;
  }
  const spEl = el('inspLiveSpeed');
  if (spEl) spEl.textContent = `${Math.round(vs.bearingDeg)}° · ${Math.round(vs.speedKmph)} km/h`;
  const legEl = el('inspLiveLeg');
  if (legEl) legEl.textContent = `${vs.fromNodeId ?? '—'} → ${vs.toNodeId ?? '—'}`;
  const stpEl = el('inspLiveStops');
  if (stpEl) stpEl.textContent = `${vs.stopsDone} / ${vs.stopsTotal}`;
  const nxtEl = el('inspLiveNext');
  if (nxtEl) nxtEl.textContent = `${vs.nextStopId ?? '—'} / ${vs.destinationNodeId ?? '—'}`;
}

export function openMapInspector(kind, id, extra = null) {
  _openInspectorKind = kind;
  _openInspectorId = id;
  const drawer = el('mapInspectorDrawer');
  const eyebrow = el('inspEyebrow');
  const title = el('inspTitle');
  const badge = el('inspAuditBadge');
  const body = el('inspBody');
  if (!drawer || !body || !state.problem) return;

  const kv = (k, v) => (
    `<div class="flex items-start justify-between gap-3 py-1.5 border-b border-slate-800/80 last:border-0">
       <span class="text-slate-400 shrink-0">${escapeHtml(k)}</span>
       <span dir="ltr" class="font-mono text-[11px] font-medium text-slate-100 text-end tabular-nums break-all">${v}</span>
     </div>`
  );

  badge.classList.add('hidden');
  let html = '';

  if (kind === 'vehicle') {
    const veh = (state.problem.vehicles ?? []).find((v) => v.id === id);
    if (!veh) return;
    const r = state.result?.routes?.[id] ?? null;
    const simState = getVehicleStateAtTime(veh, r, state.problem, state.result, state.sim.timeMin);
    const violations = getViolationsFor(id);

    eyebrow.textContent = `${simState.icon} ${simState.modeLabel}`;
    title.textContent = simState.id;
    if (state.result) {
      badge.classList.remove('hidden');
      if (violations.length) {
        badge.textContent = 'VIOLATION';
        badge.className = 'font-mono text-[10px] font-bold text-rose-400';
      } else {
        badge.textContent = r ? 'ACTIVE' : 'IDLE';
        badge.className = `font-mono text-[10px] font-bold ${r ? 'text-emerald-400' : 'text-slate-400'}`;
      }
    }

    const posStr = Number.isFinite(simState.lat) && Number.isFinite(simState.lon)
      ? `${simState.lat.toFixed(4)}, ${simState.lon.toFixed(4)}`
      : `(${simState.x.toFixed(1)}, ${simState.y.toFixed(1)})`;

    const isFollowing = state.followVehicleId === id;
    html += `<div class="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-2">
      <div class="flex items-center justify-between gap-2 text-[11px]">
        <div class="flex items-center gap-2 min-w-0">
          <span class="text-slate-400">Status</span>
          <span id="inspLiveStatus" class="font-mono font-bold uppercase text-sky-300 truncate">${escapeHtml(simState.status.replace('_', ' '))}</span>
        </div>
        <button id="inspFollowBtn" type="button" class="${isFollowing ? 'min-h-[28px] px-2.5 rounded-md border border-sky-400 bg-sky-400 text-slate-950 text-[11px] font-bold cursor-pointer' : 'min-h-[28px] px-2.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 text-[11px] font-semibold text-slate-200 cursor-pointer'}">${isFollowing ? 'Following' : 'Follow'}</button>
      </div>
      <div class="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
        <div id="inspLiveBar" class="h-full rounded-full transition-all" style="width:${simState.energyPct}%;background:${simState.energyPct < 25 ? '#f43f5e' : simState.color}"></div>
      </div>
      <div class="flex items-center justify-between text-[10px] font-mono text-slate-400 tabular-nums">
        <span id="inspLiveEnergy">${simState.isFuel ? 'Fuel' : 'Battery'}: <strong class="text-slate-100">${simState.energyOrFuel.toFixed(1)} ${simState.energyUnit}</strong> (${simState.energyPct}%)</span>
        <span id="inspLiveProgress">Progress ${simState.progressPct}%</span>
      </div>
    </div>`;

    html += `<div class="rounded-lg border border-slate-800 px-3 py-1 bg-slate-950/40">`;
    html += kv('Live Coords', `<span id="inspLiveCoords">${escapeHtml(posStr)}</span>`);
    html += kv('Heading / Speed', `<span id="inspLiveSpeed">${Math.round(simState.bearingDeg)}° · ${Math.round(simState.speedKmph)} km/h</span>`);
    html += kv('Current Leg', `<span id="inspLiveLeg">${escapeHtml(simState.fromNodeId ?? '—')} → ${escapeHtml(simState.toNodeId ?? '—')}</span>`);
    html += kv('Next / Final Dest', `<span id="inspLiveNext">${escapeHtml(simState.nextStopId ?? '—')} / ${escapeHtml(simState.destinationNodeId ?? '—')}</span>`);
    html += kv('Stops Completed', `<span id="inspLiveStops">${simState.stopsDone} / ${simState.stopsTotal}</span>`);
    html += kv('Payload / Cap', `${simState.payload.toFixed(1)} / ${simState.capacity}`);
    if (simState.flightLevel) html += kv('Flight Level', escapeHtml(simState.flightLevel));
    else if (Number.isFinite(simState.altitudeM)) html += kv('Altitude', `${Math.round(simState.altitudeM)} m`);
    if (r) {
      html += kv('Route Distance', `${Number(r.distance_km ?? 0).toFixed(1)} km`);
      if (simState.isFuel) html += kv('CO₂ Emissions', `${Number(r.kg_co2 ?? 0).toFixed(1)} kg`);
    }
    html += `</div>`;

    if (r?.events?.length) {
      html += `<div class="space-y-1"><div class="text-[11px] font-semibold text-slate-300">Stop Sequence</div>`;
      html += r.events.map((ev, i) => `
        <button type="button" dir="ltr" data-jump-node="${escapeHtml(ev.node_id)}" class="w-full text-left flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-md hover:bg-slate-800 cursor-pointer border border-transparent hover:border-slate-700">
          <span class="font-mono text-[11px] font-semibold text-slate-100">${i}. ${escapeHtml(ev.node_id)} <span class="font-sans font-normal text-slate-400">${escapeHtml(ev.sync_role || ev.kind)}</span></span>
          <span class="font-mono text-[10px] text-slate-400 tabular-nums">${Number(ev.arrival_min).toFixed(0)}m</span>
        </button>`).join('');
      html += `</div>`;
    }
  } else if (kind === 'node') {
    const n = getAllNodes().find((x) => x.id === id);
    if (!n) return;
    const hz = state.problem.hazards ?? {};
    const disabledSet = new Set(hz.disabled_stations ?? []);
    const unassignedSet = new Set(state.result?.unassigned_customers ?? []);
    const evMap = gatherNodeEventsMap();
    const visits = evMap[n.id] ?? [];
    const roles = gatherTandemNodeRoles()[n.id];
    const violations = getViolationsFor(n.id);

    eyebrow.textContent = n.kind.replace('_', ' ');
    title.textContent = n.name ? `${n.name} (${n.id})` : n.id;

    if (state.result) {
      badge.classList.remove('hidden');
      if (violations.length) {
        badge.textContent = tLabel('map_status_violation', 'VIOLATION');
        badge.className = 'font-mono text-[10px] font-bold text-rose-400';
      } else if (n.kind === 'customer' && unassignedSet.has(n.id)) {
        badge.textContent = tLabel('map_status_unassigned', 'Unassigned');
        badge.className = 'font-mono text-[10px] font-bold text-rose-400';
      } else if (n.kind === 'customer' && visits.some((x) => Number.isFinite(x.ev.arrival_min) && x.ev.arrival_min > n.due_time + 1e-4)) {
        badge.textContent = tLabel('map_status_late', 'Late');
        badge.className = 'font-mono text-[10px] font-bold text-amber-400';
      } else {
        badge.textContent = tLabel('map_status_pass', 'PASS');
        badge.className = 'font-mono text-[10px] font-bold text-emerald-400';
      }
    }

    const pos = Number.isFinite(n.lat) && Number.isFinite(n.lon)
      ? `${n.lat.toFixed(4)}, ${n.lon.toFixed(4)}`
      : `(${n.x}, ${n.y})`;
    html += `<div class="rounded-lg border border-slate-800 px-3 py-1 bg-slate-950/40">`;
    html += kv('ID', escapeHtml(n.id));
    html += kv('Coords', escapeHtml(pos));
    if (Number.isFinite(n.elevation_m)) html += kv('Elevation', `${Math.round(n.elevation_m)} m`);
    if (n.kind === 'station') {
      html += kv('Status', disabledSet.has(n.id) ? '<span class="text-rose-400">Offline</span>' : '<span class="text-emerald-400">Active</span>');
      html += kv('Power', `${n.charging_power_kw ?? '—'} kW`);
    } else if (n.kind === 'fuel_station') {
      html += kv('Status', disabledSet.has(n.id) ? '<span class="text-rose-400">Offline</span>' : '<span class="text-emerald-400">Active</span>');
      html += kv('Refuel Rate', `${n.refuel_rate_lpm ?? 80} L/min`);
    } else if (n.kind === 'airport') {
      html += kv('Turnaround', `${n.turnaround_minutes ?? 60} min`);
      html += kv('Jet-A1 Rate', `${n.refuel_rate_lpm ?? 1800} L/min`);
    } else if (n.kind === 'transfer_hub') {
      html += kv('Handoff', `${n.transfer_minutes ?? 25} min`);
    } else if (n.kind === 'drone_hub') {
      html += kv('Battery Swap', `${n.swap_minutes ?? 3} min`);
    } else if (n.kind === 'customer') {
      html += kv('Demand', `${n.demand ?? 0}`);
      html += kv('Time Window', `[${n.ready_time ?? 0}, ${n.due_time ?? '—'}] min`);
      html += kv('Service', `${n.service_minutes ?? 0} min`);
      if (n.required_mode) html += kv('Required Mode', escapeHtml(n.required_mode));
      else if (n.allowed_modes?.length) html += kv('Allowed Modes', escapeHtml(n.allowed_modes.join(', ')));
    } else if (n.kind === 'depot') {
      html += kv('Fleet Size', `${state.problem.vehicles?.length ?? 0}`);
    }
    if (roles) {
      const rTxt = [...roles].map((r) => (r === 'drone_launch' ? tLabel('map_drone_launch', 'Drone Launch') : tLabel('map_drone_recover', 'Drone Recover'))).join(', ');
      html += kv('Tandem Sync', escapeHtml(rTxt));
    }
    html += `</div>`;

    if (visits.length) {
      html += `<div class="space-y-1.5"><div class="text-[11px] font-semibold text-slate-300">Route Visits</div>`;
      for (const v of visits) {
        const isFuel = v.mode === 'ice_truck' || v.mode === 'cargo_plane';
        const unit = isFuel ? 'L' : 'kWh';
        html += `<button type="button" data-jump-veh="${escapeHtml(v.vid)}" class="w-full text-start rounded-lg border border-slate-800 hover:border-sky-400 bg-slate-950/60 p-2.5 cursor-pointer">
          <div class="flex items-center justify-between gap-2">
            <span class="font-mono font-bold text-slate-100">${escapeHtml(v.vid)}</span>
            <span class="text-[10px] font-mono text-slate-400">${escapeHtml(v.mode)}</span>
          </div>
          <div class="mt-1 font-mono text-[11px] text-slate-300 tabular-nums">
            ${Number(v.ev.arrival_min).toFixed(1)} → ${Number(v.ev.departure_min).toFixed(1)} min
            · ${Number(v.ev.battery_arrival_kwh).toFixed(1)}/${Number(v.ev.battery_departure_kwh).toFixed(1)} ${unit}
            ${Number.isFinite(v.ev.altitude_m) ? ` · ${escapeHtml(formatAltDisplay(v.ev.altitude_m, v.mode))}` : ''}
          </div>
        </button>`;
      }
      html += `</div>`;
    }
    if (violations.length) {
      html += `<div class="rounded-lg border border-rose-500/40 bg-rose-950/40 p-2.5 text-rose-200 space-y-1"><div class="font-semibold">Audit Violations</div>${violations.map((x) => `<div class="font-mono text-[11px]">· ${escapeHtml(x)}</div>`).join('')}</div>`;
    }
  } else if (kind === 'route') {
    const r = state.result?.routes?.[id];
    if (!r) return;
    const mode = r.mode ?? 'ev_truck';
    const isFuel = mode === 'ice_truck' || mode === 'cargo_plane';
    const violations = getViolationsFor(id);
    const alts = (r.events ?? []).map((e) => e.altitude_m).filter(Number.isFinite);
    const cruAlt = alts.length ? Math.max(...alts) : null;

    eyebrow.textContent = `Route · ${MODE_META[mode]?.label ?? mode}`;
    title.textContent = id;
    badge.classList.remove('hidden');
    badge.textContent = violations.length ? 'VIOLATION' : 'PASS';
    badge.className = `font-mono text-[10px] font-bold ${violations.length ? 'text-rose-400' : 'text-emerald-400'}`;

    html += `<div class="rounded-lg border border-slate-800 px-3 py-1 bg-slate-950/40">`;
    html += kv('Mode', escapeHtml(mode));
    html += kv('Stops', `${(r.customer_order ?? []).length}`);
    html += kv('Distance', `${Number(r.distance_km ?? 0).toFixed(2)} km`);
    html += kv('Drive / Stop', `${Number(r.drive_minutes ?? 0).toFixed(1)} / ${Number(r.charging_minutes ?? 0).toFixed(1)} min`);
    if (isFuel) {
      html += kv('Fuel Burn', `${Number(r.fuel_liters_used ?? 0).toFixed(1)} L`);
      html += kv('CO₂', `${Number(r.kg_co2 ?? 0).toFixed(1)} kg`);
    } else {
      html += kv('Energy Used', `${Number(r.energy_used_kwh ?? 0).toFixed(2)} kWh`);
    }
    if (cruAlt !== null) html += kv('Cruise Layer', escapeHtml(formatAltDisplay(cruAlt, mode)));
    if (r.hold_minutes) html += kv('Airspace Hold', `${r.hold_minutes} min`);
    html += `</div>`;

    if ((r.events ?? []).length) {
      html += `<div class="space-y-1"><div class="text-[11px] font-semibold text-slate-300">Stop Sequence</div>`;
      html += (r.events ?? []).map((ev, i) => `
        <button type="button" data-jump-node="${escapeHtml(ev.node_id)}" class="w-full text-start flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-md hover:bg-slate-800 cursor-pointer border border-transparent hover:border-slate-700">
          <span class="font-mono text-[11px] font-semibold text-slate-100">${i}. ${escapeHtml(ev.node_id)} <span class="font-sans font-normal text-slate-400">${escapeHtml(ev.sync_role || ev.kind)}</span></span>
          <span class="font-mono text-[10px] text-slate-400 tabular-nums">${Number(ev.arrival_min).toFixed(0)}m</span>
        </button>`).join('');
      html += `</div>`;
    }
    if (violations.length) {
      html += `<div class="rounded-lg border border-rose-500/40 bg-rose-950/40 p-2.5 text-rose-200 space-y-1"><div class="font-semibold">Audit Violations</div>${violations.map((x) => `<div class="font-mono text-[11px]">· ${escapeHtml(x)}</div>`).join('')}</div>`;
    }
  } else if (kind === 'storm') {
    const z = extra || (state.problem.hazards?.zones ?? []).find((x) => x.id === id);
    if (!z) return;
    eyebrow.textContent = 'Weather Hazard';
    title.textContent = z.label ?? z.id;
    html += `<div class="rounded-lg border border-amber-500/40 px-3 py-1 bg-amber-950/30">`;
    html += kv('Zone ID', escapeHtml(z.id));
    html += kv('Radius', `${z.radius ?? 0} km`);
    html += kv('Speed Multiplier', `${Math.round((z.speed_mult ?? 1) * 100)}%`);
    html += kv('Energy Multiplier', `${Number(z.energy_mult ?? 1).toFixed(2)}×`);
    if (Number.isFinite(z.lat) && Number.isFinite(z.lon)) html += kv('Center', `${z.lat.toFixed(4)}, ${z.lon.toFixed(4)}`);
    html += `</div>`;
  } else if (kind === 'nfz') {
    const z = extra || (state.problem.hazards?.no_fly_zones ?? []).find((x) => x.id === id);
    if (!z) return;
    const nfzCount = state.result?.audit?.no_fly_violations ?? 0;
    eyebrow.textContent = 'No-Fly Zone';
    title.textContent = z.label ?? z.id;
    if (state.result) {
      badge.classList.remove('hidden');
      badge.textContent = nfzCount > 0 ? `${nfzCount} VIOLATION` : 'PASS';
      badge.className = `font-mono text-[10px] font-bold ${nfzCount > 0 ? 'text-rose-400' : 'text-emerald-400'}`;
    }
    html += `<div class="rounded-lg border border-rose-500/40 px-3 py-1 bg-rose-950/30">`;
    html += kv('NFZ ID', escapeHtml(z.id));
    html += kv('Radius', `${z.radius ?? 0} km`);
    html += kv('Altitude Floor', `${z.min_altitude_m ?? 0} m`);
    html += kv('Altitude Ceiling', `${z.max_altitude_m ?? '∞'} m`);
    if (Number.isFinite(z.lat) && Number.isFinite(z.lon)) html += kv('Center', `${z.lat.toFixed(4)}, ${z.lon.toFixed(4)}`);
    html += `</div>`;
  }

  body.innerHTML = html;
  const followBtn = el('inspFollowBtn');
  if (followBtn && kind === 'vehicle') {
    followBtn.addEventListener('click', () => {
      if (state.followVehicleId === id) {
        state.followVehicleId = null;
        followBtn.textContent = 'Follow';
        followBtn.className = 'min-h-[28px] px-2.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 text-[11px] font-semibold text-slate-200 cursor-pointer';
      } else {
        state.followVehicleId = id;
        followBtn.textContent = 'Following';
        followBtn.className = 'min-h-[28px] px-2.5 rounded-md border border-sky-400 bg-sky-400 text-slate-950 text-[11px] font-bold cursor-pointer';
        updateSimulationMarkers();
      }
    });
  }
  body.querySelectorAll('[data-jump-veh]').forEach((btn) => {
    btn.addEventListener('click', () => highlightAndInspectRoute(btn.getAttribute('data-jump-veh')));
  });
  body.querySelectorAll('[data-jump-node]').forEach((btn) => {
    btn.addEventListener('click', () => jumpToNode(btn.getAttribute('data-jump-node')));
  });
  if (window.innerWidth < 1024 && state.leftOpen) {
    el('closeLeftBtn')?.click();
  }
  drawer.classList.add('open');
  drawer.parentElement?.classList.add('inspector-open');
}

export function highlightAndInspectRoute(vid, inspectAsVehicle = false) {
  state.highlightVehicleId = state.result?.routes?.[vid] ? vid : null;
  state.selectedVehicleId = vid;
  if (state.highlightVehicleId) el('clearRouteHighlightBtn')?.classList.remove('hidden');
  _callbacks.onRouteSelected(vid);
  renderActiveMap(false);
  openMapInspector(inspectAsVehicle || !state.result?.routes?.[vid] ? 'vehicle' : 'route', vid);

  if (state.viewMode === 'map' && state.leafletMap && isGeoProblem() && state.result?.routes?.[vid]) {
    const nodeMap = Object.fromEntries(getAllNodes().map((n) => [n.id, n]));
    const pts = (state.result.routes[vid].events ?? [])
      .map((e) => nodeMap[e.node_id])
      .filter((n) => n && Number.isFinite(n.lat) && Number.isFinite(n.lon))
      .map((n) => [n.lat, n.lon]);
    if (pts.length >= 2) {
      state.leafletMap.flyToBounds(window.L.latLngBounds(pts).pad(0.24), { duration: 0.55 });
    }
  }
}

export function jumpToNode(nodeId) {
  const n = getAllNodes().find((x) => x.id === nodeId);
  if (!n) return;
  state.selectedNodeId = n.id;
  _callbacks.onNodeSelected(n.id);
  openMapInspector('node', n.id);
  if (state.viewMode === 'map' && state.leafletMap && Number.isFinite(n.lat) && Number.isFinite(n.lon)) {
    state.leafletMap.flyTo([n.lat, n.lon], Math.max(state.leafletMap.getZoom(), 10), { duration: 0.55 });
  }
  renderActiveMap(false);
}

export function fitAllNodes() {
  clearRouteHighlight();
  if (state.viewMode === 'map' && state.leafletMap && isGeoProblem()) {
    const nodes = getAllNodes().filter((n) => Number.isFinite(n.lat) && Number.isFinite(n.lon));
    if (nodes.length) {
      state.leafletMap.flyToBounds(window.L.latLngBounds(nodes.map((n) => [n.lat, n.lon])).pad(0.18), { duration: 0.55 });
    }
  } else {
    renderActiveMap(true);
  }
}

function handleMapPlacement(wx, wy, hitNode, lat = null, lon = null) {
  const hz = (state.problem.hazards = state.problem.hazards ?? { zones: [], barriers: [], disabled_stations: [] });
  if (state.tool === 'inspect') {
    if (hitNode) {
      state.selectedNodeId = hitNode.id;
      _callbacks.onNodeSelected(hitNode.id);
      openMapInspector('node', hitNode.id);
      renderActiveMap(false);
    }
    return;
  }
  if (state.tool === 'customer') {
    const id = `C${state.problem.customers.length + 1}`;
    const c = { id, x: Math.round(wx * 100) / 100, y: Math.round(wy * 100) / 100, demand: 10, ready_time: 0, due_time: Number(state.problem.depot.due_time ?? 14400), service_minutes: 10 };
    if (Number.isFinite(lat) && Number.isFinite(lon)) {
      c.lat = Number(lat.toFixed(6));
      c.lon = Number(lon.toFixed(6));
    }
    state.problem.customers.push(c);
    state.selectedNodeId = id;
    _callbacks.onScenarioChange(`Added customer ${id}`);
    return;
  }
  if (state.tool === 'station') {
    const id = `S${state.problem.stations.length + 1}`;
    const st = { id, kind: 'station', x: Math.round(wx * 100) / 100, y: Math.round(wy * 100) / 100, charging_power_kw: 120 };
    if (Number.isFinite(lat) && Number.isFinite(lon)) {
      st.lat = Number(lat.toFixed(6));
      st.lon = Number(lon.toFixed(6));
    }
    state.problem.stations.push(st);
    state.selectedNodeId = id;
    _callbacks.onScenarioChange(`Added EV charger ${id} (120 kW)`);
    return;
  }
  if (state.tool === 'outage') {
    if (!hitNode || hitNode.kind === 'customer' || hitNode.kind === 'depot') {
      toast('Click a charging or fuel station to toggle outage');
      return;
    }
    const disabled = new Set(hz.disabled_stations ?? []);
    if (disabled.has(hitNode.id)) {
      disabled.delete(hitNode.id);
      toast(`${hitNode.id} restored`);
    } else {
      disabled.add(hitNode.id);
      toast(`${hitNode.id} offline`);
    }
    hz.disabled_stations = [...disabled];
    _callbacks.onScenarioChange();
    return;
  }
  if (state.tool === 'storm') {
    const z = { id: `Z${(hz.zones?.length ?? 0) + 1}`, x: Math.round(wx * 100) / 100, y: Math.round(wy * 100) / 100, radius: isGeoProblem() ? 8 : 10, speed_mult: 0.45, energy_mult: 1.5 };
    if (Number.isFinite(lat) && Number.isFinite(lon)) {
      z.lat = Number(lat.toFixed(6));
      z.lon = Number(lon.toFixed(6));
    }
    hz.zones = hz.zones ?? [];
    hz.zones.push(z);
    _callbacks.onScenarioChange(`Added storm zone ${z.id}`);
    return;
  }
  if (state.tool === 'barrier') {
    if (!state.barrierStart) {
      state.barrierStart = { x: wx, y: wy, lat, lon };
      renderActiveMap(false);
      toast('Barrier start set — click second point');
    } else {
      const b = { id: `B${(hz.barriers?.length ?? 0) + 1}`, x1: state.barrierStart.x, y1: state.barrierStart.y, x2: wx, y2: wy };
      if (Number.isFinite(state.barrierStart.lat) && Number.isFinite(lat)) {
        b.lat1 = state.barrierStart.lat;
        b.lon1 = state.barrierStart.lon;
        b.lat2 = lat;
        b.lon2 = lon;
      }
      hz.barriers = hz.barriers ?? [];
      hz.barriers.push(b);
      state.barrierStart = null;
      _callbacks.onScenarioChange(`Blocked road ${b.id}`);
    }
  }
}

export function updateSimulationMarkers() {
  if (!state.problem) return;
  if (state.viewMode !== 'map') {
    drawCanvas();
    return;
  }
  if (!state.leafletMap || !state.leafletVehicleLayer || !isGeoProblem()) return;

  const L = window.L;
  const map = state.leafletMap;
  if (!map._loaded) return;
  const fleet = getFleetStateAtTime(state.problem, state.result, state.sim.timeMin);
  const visibleFleet = [];
  const seen = new Set();

  for (const vs of fleet) {
    if (state.layers[vs.mode] === false || !Number.isFinite(vs.lat) || !Number.isFinite(vs.lon)) continue;
    seen.add(vs.id);
    const pt = map.latLngToContainerPoint([vs.lat, vs.lon]);
    visibleFleet.push({ vs, px: pt.x, py: pt.y });
  }

  // Screen-space fan-out so co-located wide vehicle pills at hubs stay fully legible & clickable
  const offsets = computeMarkerSpreadOffsets(
    visibleFleet.map((item) => ({ id: item.vs.id, px: item.px, py: item.py })),
    58,
    56,
  );

  let followedState = null;
  for (const { vs } of visibleFleet) {
    if (state.followVehicleId && vs.id === state.followVehicleId) followedState = vs;
    const isSel = state.selectedVehicleId === vs.id || state.highlightVehicleId === vs.id;
    const off = offsets.get(vs.id) ?? { dx: 0, dy: 0, stacked: false };
    const statusDot = vs.status === 'en_route' ? '#38bdf8' : (vs.status === 'charging' || vs.status === 'refueling' ? '#f59e0b' : (vs.status === 'completed' ? '#10b981' : '#64748b'));
    const barColor = vs.energyPct < 25 ? '#f43f5e' : vs.color;
    const transformStr = `translate(calc(-50% + ${off.dx}px), calc(-50% + ${off.dy}px))`;
    const tipText = `${vs.icon} ${vs.id} · ${vs.status.replace('_', ' ')} (${vs.energyPct}%)${vs.speedKmph > 0 ? ` · ${Math.round(vs.speedKmph)} km/h` : ''}`;
    const zIdx = isSel ? 1200 : (vs.status === 'en_route' ? 950 : 800);

    let entry = _markerCache.get(vs.id);
    if (!entry) {
      const rootEl = document.createElement('div');
      rootEl.className = 'vehicle-marker-badge';
      rootEl.innerHTML =
        `<span class="veh-status-dot"></span>` +
        `<span class="vehicle-marker-icon"></span>` +
        `<span class="veh-id-lbl"></span>` +
        `<span class="veh-mini-bar"><span class="veh-mini-fill"></span></span>`;
      const m = L.marker([vs.lat, vs.lon], {
        icon: L.divIcon({ className: '', html: rootEl, iconSize: [0, 0], iconAnchor: [0, 0] }),
        zIndexOffset: zIdx,
      }).addTo(state.leafletVehicleLayer);
      m.bindTooltip(tipText, { direction: 'top', offset: [0, -18] });
      m.on('click', (ev) => {
        L.DomEvent.stopPropagation(ev);
        highlightAndInspectRoute(vs.id, true);
      });
      entry = {
        marker: m,
        rootEl,
        dotEl: rootEl.querySelector('.veh-status-dot'),
        iconEl: rootEl.querySelector('.vehicle-marker-icon'),
        idEl: rootEl.querySelector('.veh-id-lbl'),
        fillEl: rootEl.querySelector('.veh-mini-fill'),
        lastColor: '',
        lastIcon: '',
        lastId: '',
        lastDot: '',
        lastPct: -1,
        lastSel: null,
        lastTransform: '',
        lastTip: tipText,
        lastZ: zIdx,
      };
      _markerCache.set(vs.id, entry);
      state.leafletVehicleMarkers.set(vs.id, m);
    } else {
      entry.marker.setLatLng([vs.lat, vs.lon]);
    }

    // Mutate only DOM properties that actually changed (zero 60fps icon recreation)
    if (entry.lastColor !== vs.color) {
      entry.rootEl.style.setProperty('--veh-color', vs.color);
      entry.lastColor = vs.color;
    }
    if (entry.lastIcon !== vs.icon) {
      entry.iconEl.textContent = vs.icon;
      entry.lastIcon = vs.icon;
    }
    if (entry.lastId !== vs.id) {
      entry.idEl.textContent = vs.id;
      entry.lastId = vs.id;
    }
    if (entry.lastDot !== statusDot) {
      entry.dotEl.style.background = statusDot;
      entry.lastDot = statusDot;
    }
    if (entry.lastPct !== vs.energyPct) {
      entry.fillEl.style.width = `${Math.max(4, Math.min(100, vs.energyPct))}%`;
      entry.fillEl.style.background = barColor;
      entry.lastPct = vs.energyPct;
    }
    if (entry.lastSel !== isSel) {
      entry.rootEl.classList.toggle('is-selected', isSel);
      entry.lastSel = isSel;
    }
    if (entry.lastTransform !== transformStr) {
      entry.rootEl.style.transform = transformStr;
      entry.lastTransform = transformStr;
    }
    if (entry.lastZ !== zIdx) {
      entry.marker.setZIndexOffset(zIdx);
      entry.lastZ = zIdx;
    }
    if (entry.lastTip !== tipText) {
      entry.marker.setTooltipContent(tipText);
      entry.lastTip = tipText;
    }
  }

  for (const [vid, m] of state.leafletVehicleMarkers.entries()) {
    if (!seen.has(vid)) {
      state.leafletVehicleLayer.removeLayer(m);
      state.leafletVehicleMarkers.delete(vid);
      _markerCache.delete(vid);
    }
  }

  if (followedState && Number.isFinite(followedState.lat) && Number.isFinite(followedState.lon)) {
    map.panTo([followedState.lat, followedState.lon], { animate: false });
  }
}

export function renderLeafletLayer(fitBounds = false) {
  if (!state.leafletMap || !state.leafletLayers || !state.problem || !isGeoProblem()) return;
  const L = window.L;
  const group = state.leafletLayers;
  group.clearLayers();
  el('leafletMap')?.classList.toggle('leaflet-show-contours', Boolean(state.layers.contours));

  const nodes = getAllNodes().filter((n) => Number.isFinite(n.lat) && Number.isFinite(n.lon));
  const nodeMap = Object.fromEntries(nodes.map((n) => [n.id, n]));
  const hz = state.problem.hazards ?? { zones: [], no_fly_zones: [], barriers: [], disabled_stations: [] };
  const disabledSet = new Set(hz.disabled_stations ?? []);
  const unassignedSet = new Set(state.result?.unassigned_customers ?? []);
  const tandemRoles = gatherTandemNodeRoles();
  const evMap = gatherNodeEventsMap();

  if (state.layers.storms) {
    for (const z of hz.zones ?? []) {
      if (!Number.isFinite(z.lat) || !Number.isFinite(z.lon)) continue;
      const circle = L.circle([z.lat, z.lon], {
        radius: z.radius * 1000,
        color: '#F59E0B',
        weight: 1.8,
        dashArray: '6 4',
        fillColor: '#F59E0B',
        fillOpacity: 0.14,
        interactive: true,
      }).addTo(group);
      circle.bindTooltip(`Storm: ${escapeHtml(z.label ?? z.id)} · r=${z.radius} km`, { sticky: true });
      circle.on('click', (ev) => {
        L.DomEvent.stopPropagation(ev);
        openMapInspector('storm', z.id, z);
      });
    }
  }

  if (state.layers.nfz) {
    for (const nfz of hz.no_fly_zones ?? []) {
      if (!Number.isFinite(nfz.lat) || !Number.isFinite(nfz.lon)) continue;
      const circle = L.circle([nfz.lat, nfz.lon], {
        radius: (nfz.radius ?? 0) * 1000,
        color: '#F43F5E',
        weight: 2,
        dashArray: '8 4',
        fillColor: '#F43F5E',
        fillOpacity: 0.13,
        interactive: true,
      }).addTo(group);
      circle.bindTooltip(`NFZ: ${escapeHtml(nfz.label ?? nfz.id)} (${nfz.min_altitude_m ?? 0}–${nfz.max_altitude_m ?? '∞'}m)`, { sticky: true });
      circle.on('click', (ev) => {
        L.DomEvent.stopPropagation(ev);
        openMapInspector('nfz', nfz.id, nfz);
      });
    }
  }

  const gnnEdges = state.result?.metadata?.gnn_edges ?? [];
  if (state.layers.heatmap && gnnEdges.length) {
    for (const e of gnnEdges) {
      const a = nodeMap[e.from];
      const b = nodeMap[e.to];
      if (!a || !b) continue;
      L.polyline([[a.lat, a.lon], [b.lat, b.lon]], {
        color: '#38BDF8',
        weight: 1 + e.prob * 1.2,
        opacity: Math.max(0.05, e.prob * 0.22),
        interactive: false,
      }).addTo(group);
    }
  }

  const routesObj = state.result?.routes ?? {};
  const routingPolys = state.result?.metadata?.routing_polylines ?? {};
  const custColor = {};
  Object.entries(routesObj).forEach(([vid, r], idx) => {
    const rMode = r.mode ?? 'ev_truck';
    if (state.layers[rMode] === false) return;
    const st = getRouteStyle(r, idx);
    (r.customer_order ?? []).forEach((cid) => { custColor[cid] = st.color; });
    const events = r.events ?? [];
    if (events.length < 2) return;
    const isDimmed = Boolean(state.highlightVehicleId && state.highlightVehicleId !== vid);
    const isFocused = state.highlightVehicleId === vid;
    const isGround = rMode === 'ev_truck' || rMode === 'ice_truck';
    const isPlane = rMode === 'cargo_plane';
    const isDrone = rMode === 'drone';

    const pathPts = [];
    for (let i = 0; i < events.length - 1; i++) {
      const a = nodeMap[events[i].node_id];
      const b = nodeMap[events[i + 1].node_id];
      if (!a || !b) continue;
      const roadKey = `${a.id}->${b.id}`;
      let seg;
      if (isGround && Array.isArray(routingPolys[roadKey]) && routingPolys[roadKey].length >= 2) {
        seg = routingPolys[roadKey];
      } else if (isPlane) {
        seg = computeCurvedGeoArc(a, b, 24);
      } else {
        seg = [[a.lat, a.lon], [b.lat, b.lon]];
      }
      if (i > 0) seg = seg.slice(1);
      pathPts.push(...seg);
    }
    if (pathPts.length < 2) return;

    L.polyline(pathPts, {
      color: st.color,
      weight: isFocused ? 5 : (isPlane ? 3 : (isDrone ? 2.6 : 3.4)),
      opacity: isDimmed ? 0.14 : (isFocused ? 1 : 0.88),
      dashArray: isPlane ? '9 7' : (isDrone ? '2 6' : (isFocused && state.sim.playing ? '10 6' : null)),
      className: isFocused && state.sim.playing ? 'route-flow-anim' : '',
      lineCap: 'round',
      lineJoin: 'round',
      interactive: false,
    }).addTo(group);

    const hitLine = L.polyline(pathPts, {
      color: st.color,
      weight: 16,
      opacity: 0.001,
      interactive: true,
    }).addTo(group);
    hitLine.bindTooltip(`${escapeHtml(vid)} · ${escapeHtml(MODE_META[rMode]?.label ?? rMode)} · ${Number(r.distance_km ?? 0).toFixed(1)} km`, { sticky: true });
    hitLine.on('click', (ev) => {
      L.DomEvent.stopPropagation(ev);
      highlightAndInspectRoute(vid, false);
    });

    if (!isDimmed) {
      const midIdx = Math.floor(pathPts.length / 2);
      const p1 = pathPts[Math.max(0, midIdx - 1)];
      const p2 = pathPts[Math.min(pathPts.length - 1, midIdx)];
      if (p1 && p2 && (p1[0] !== p2[0] || p1[1] !== p2[1])) {
        L.marker(p2, {
          icon: arrowIcon(segAngleDeg(p1, p2), st.color, isFocused ? 16 : 13),
          interactive: false,
        }).addTo(group);
      }
    }
  });

  for (const b of hz.barriers ?? []) {
    if ([b.lat1, b.lon1, b.lat2, b.lon2].every(Number.isFinite)) {
      const line = L.polyline([[b.lat1, b.lon1], [b.lat2, b.lon2]], {
        color: '#F43F5E',
        weight: 4.5,
        dashArray: '8 5',
        interactive: true,
      }).addTo(group);
      line.bindTooltip(`Road Closure: ${escapeHtml(b.label ?? b.id)}`, { sticky: true });
    }
  }

  for (const n of nodes) {
    if (n.kind === 'station' && !state.layers.chargers) continue;
    if (n.kind === 'fuel_station' && !state.layers.fuel) continue;
    if ((n.kind === 'airport' || n.kind === 'transfer_hub' || n.kind === 'drone_hub') && !state.layers.hubs) continue;

    const isSel = n.id === state.selectedNodeId;
    const off = disabledSet.has(n.id);
    const roles = tandemRoles[n.id];
    const elevBadge = Number.isFinite(n.elevation_m) ? `<span class="elev-badge">${Math.round(n.elevation_m)}m</span>` : '';
    const mini = `<span class="node-mini-lbl">${escapeHtml(n.id)}</span>${elevBadge}`;
    let html = '';
    let label = '';
    let sz = 20;

    if (n.kind === 'depot') {
      sz = 24;
      html = `<div style="position:relative;width:22px;height:22px;background:#0f172a;color:#f8fafc;font-size:11px;font-weight:700;line-height:18px;text-align:center;border:2px solid #38bdf8;border-radius:5px;box-shadow:0 0 12px rgba(56,189,248,0.4)">D${mini}</div>`;
      label = `${n.name ?? n.id} (Depot)`;
    } else if (n.kind === 'station') {
      sz = 20;
      html = `<div style="position:relative;width:18px;height:18px;background:${off ? '#475569' : '#f59e0b'};color:#090d16;font-size:10px;line-height:14px;text-align:center;border:2px solid ${off ? '#f43f5e' : '#090d16'};border-radius:9999px">⚡${mini}</div>`;
      label = `${n.name ?? n.id} · EV ${n.charging_power_kw} kW`;
    } else if (n.kind === 'fuel_station') {
      sz = 18;
      html = `<div style="position:relative;width:15px;height:15px;background:${off ? '#475569' : '#f97316'};border:2px solid ${off ? '#f43f5e' : '#090d16'};border-radius:3px;transform:rotate(45deg)"><span class="node-mini-lbl" style="transform:translateX(-50%) rotate(-45deg);top:130%">${escapeHtml(n.id)}</span></div>`;
      label = `${n.name ?? n.id} · Fuel ${n.refuel_rate_lpm ?? 80} L/min`;
    } else if (n.kind === 'airport') {
      sz = 22;
      html = `<div style="position:relative;width:20px;height:20px;background:${off ? '#475569' : '#0284c7'};color:#fff;font-size:11px;line-height:16px;text-align:center;border:2px solid #e0f2fe;border-radius:5px;box-shadow:0 0 12px rgba(56,189,248,0.45)">✈${mini}</div>`;
      label = `${n.name ?? n.id} · Airport`;
    } else if (n.kind === 'drone_hub') {
      sz = 20;
      html = `<div style="position:relative;width:18px;height:18px;background:${off ? '#475569' : '#8b5cf6'};color:#fff;font-size:10px;line-height:14px;text-align:center;border:2px solid #ede9fe;border-radius:5px">◈${mini}</div>`;
      label = `${n.name ?? n.id} · Drone Hub`;
    } else if (n.kind === 'transfer_hub') {
      sz = 22;
      html = `<div style="position:relative;width:20px;height:20px;background:${off ? '#475569' : '#0d9488'};color:#fff;font-size:11px;line-height:16px;text-align:center;border:2px solid #ccfbf1;border-radius:5px">⇄${mini}</div>`;
      label = `${n.name ?? n.id} · Transfer Hub`;
    } else {
      const isUnassigned = unassignedSet.has(n.id);
      const isLate = (evMap[n.id] ?? []).some((x) => Number.isFinite(x.ev.arrival_min) && x.ev.arrival_min > n.due_time + 1e-4);
      const bgColor = isUnassigned ? '#f43f5e' : (isLate ? '#f59e0b' : (custColor[n.id] ?? '#38bdf8'));
      const ringBorder = isSel ? '2.5px solid #ffffff' : '1.5px solid #090d16';
      const tandemBadge = roles
        ? `<span style="position:absolute;top:-7px;right:-7px;width:11px;height:11px;border-radius:9999px;background:#a78bfa;color:#090d16;font-size:7px;line-height:11px;text-align:center;font-weight:900">${roles.has('drone_launch') ? '▲' : '▼'}</span>`
        : '';
      sz = isSel ? 18 : 14;
      html = `<div style="position:relative;width:${isSel ? 15 : 11}px;height:${isSel ? 15 : 11}px;background:${bgColor};border:${ringBorder};border-radius:9999px;box-shadow:0 0 8px rgba(0,0,0,0.6)">${tandemBadge}${mini}</div>`;
      const statusTxt = isUnassigned ? ' · UNASSIGNED' : (isLate ? ' · LATE' : '');
      label = `${n.name ?? n.id}${statusTxt} · d=${n.demand}`;
    }

    const marker = L.marker([n.lat, n.lon], {
      icon: L.divIcon({ className: '', html, iconSize: [sz, sz], iconAnchor: [sz / 2, sz / 2] }),
    }).addTo(group);
    marker.bindTooltip(escapeHtml(label), { direction: 'top', offset: [0, -10] });
    marker.on('click', (ev) => {
      L.DomEvent.stopPropagation(ev);
      handleMapPlacement(n.x, n.y, n, n.lat, n.lon);
    });
  }

  if (fitBounds && nodes.length > 0) {
    const bounds = L.latLngBounds(nodes.map((n) => [n.lat, n.lon]));
    state.leafletMap.fitBounds(bounds.pad(0.18), { animate: false });
  }

  updateSimulationMarkers();
}

// ======================== OFFLINE HIDPI CANVAS FALLBACK ========================
function getTransform() {
  const canvas = el('routeCanvas');
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(320, rect.width);
  const h = Math.max(260, rect.height);
  const nodes = getAllNodes();
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const n of nodes) {
    minX = Math.min(minX, n.x); maxX = Math.max(maxX, n.x);
    minY = Math.min(minY, n.y); maxY = Math.max(maxY, n.y);
  }
  if (!Number.isFinite(minX)) { minX = 0; maxX = 100; minY = 0; maxY = 100; }
  const pad = 54;
  const spanX = Math.max(10, maxX - minX);
  const spanY = Math.max(10, maxY - minY);
  const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY);
  const offX = (w - spanX * scale) / 2 - minX * scale;
  const offY = (h - spanY * scale) / 2 + maxY * scale;
  return {
    w, h, scale,
    toX: (x) => x * scale + offX,
    toY: (y) => offY - y * scale,
    fromX: (px) => (px - offX) / scale,
    fromY: (py) => (offY - py) / scale,
  };
}

export function drawCanvas() {
  const canvas = el('routeCanvas');
  if (!canvas || !state.problem || state.viewMode === 'map') return;
  const ctx = canvas.getContext('2d');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const t = getTransform();
  canvas.width = Math.round(t.w * dpr);
  canvas.height = Math.round(t.h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = '#090D16';
  ctx.fillRect(0, 0, t.w, t.h);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
  ctx.lineWidth = 1;
  const step = Math.max(40, Math.round(t.w / 14));
  for (let gx = 0; gx < t.w; gx += step) {
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, t.h); ctx.stroke();
  }
  for (let gy = 0; gy < t.h; gy += step) {
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(t.w, gy); ctx.stroke();
  }

  const nodes = getAllNodes();
  const nodeMap = Object.fromEntries(nodes.map((n) => [n.id, n]));
  const hz = state.problem.hazards ?? { zones: [], no_fly_zones: [], barriers: [], disabled_stations: [] };
  const disabledSet = new Set(hz.disabled_stations ?? []);

  if (state.layers.storms) {
    for (const z of hz.zones ?? []) {
      const px = t.toX(z.x), py = t.toY(z.y), rPx = z.radius * t.scale;
      ctx.save();
      ctx.fillStyle = 'rgba(245, 158, 11, 0.14)';
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.72)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.arc(px, py, rPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.restore();
    }
  }

  if (state.layers.nfz) {
    for (const nfz of hz.no_fly_zones ?? []) {
      if (!Number.isFinite(nfz.x) || !Number.isFinite(nfz.y)) continue;
      const px = t.toX(nfz.x), py = t.toY(nfz.y), rPx = (nfz.radius ?? 0) * t.scale;
      ctx.save();
      ctx.fillStyle = 'rgba(244, 63, 94, 0.14)';
      ctx.strokeStyle = 'rgba(244, 63, 94, 0.8)';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.arc(px, py, rPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.restore();
    }
  }

  const routesObj = state.result?.routes ?? {};
  const custColor = {};
  Object.keys(routesObj).forEach((vid, idx) => {
    const r = routesObj[vid];
    const rMode = r.mode ?? 'ev_truck';
    if (state.layers[rMode] === false) return;
    const st = getRouteStyle(r, idx);
    (r.customer_order ?? []).forEach((cid) => { custColor[cid] = st.color; });
    const activeFocus = state.highlightVehicleId || state.selectedVehicleId;
    const isDimmed = Boolean(activeFocus && activeFocus !== vid);
    const events = r.events ?? [];
    if (events.length < 2) return;
    const isPlane = rMode === 'cargo_plane';
    const segPts = [];
    for (let i = 0; i < events.length - 1; i++) {
      const a = nodeMap[events[i].node_id];
      const b = nodeMap[events[i + 1].node_id];
      if (!a || !b) continue;
      const x1 = t.toX(a.x), y1 = t.toY(a.y), x2 = t.toX(b.x), y2 = t.toY(b.y);
      if (i === 0) segPts.push([x1, y1]);
      if (isPlane) {
        const dx = x2 - x1, dy = y2 - y1;
        const len = Math.hypot(dx, dy);
        const bulge = Math.min(48, Math.max(14, len * 0.16));
        const cx = (x1 + x2) / 2 - (dy / Math.max(1, len)) * bulge;
        const cy = (y1 + y2) / 2 + (dx / Math.max(1, len)) * bulge;
        for (let s = 1; s <= 12; s++) {
          const u = s / 12, inv = 1 - u;
          segPts.push([inv * inv * x1 + 2 * inv * u * cx + u * u * x2, inv * inv * y1 + 2 * inv * u * cy + u * u * y2]);
        }
      } else {
        segPts.push([x2, y2]);
      }
    }
    if (segPts.length < 2) return;
    ctx.save();
    ctx.strokeStyle = st.color;
    ctx.globalAlpha = isDimmed ? 0.16 : 0.92;
    ctx.lineWidth = isDimmed ? 1.8 : 2.8;
    ctx.setLineDash(st.canvasDash);
    ctx.beginPath();
    segPts.forEach(([px, py], i) => { if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
    ctx.stroke();

    // Mid-route direction arrow
    if (!isDimmed) {
      const mid = Math.floor(segPts.length / 2);
      const p1 = segPts[Math.max(0, mid - 1)];
      const p2 = segPts[Math.min(segPts.length - 1, mid)];
      if (p1 && p2 && Math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 1) {
        const ang = Math.atan2(p2[1] - p1[1], p2[0] - p1[0]);
        ctx.translate(p2[0], p2[1]);
        ctx.rotate(ang);
        ctx.setLineDash([]);
        ctx.fillStyle = st.color;
        ctx.beginPath();
        ctx.moveTo(6, 0); ctx.lineTo(-5, -4); ctx.lineTo(-2.5, 0); ctx.lineTo(-5, 4); ctx.closePath();
        ctx.fill();
      }
    }
    ctx.restore();
  });

  for (const n of nodes) {
    if (n.kind === 'station' && !state.layers.chargers) continue;
    if (n.kind === 'fuel_station' && !state.layers.fuel) continue;
    if ((n.kind === 'airport' || n.kind === 'transfer_hub' || n.kind === 'drone_hub') && !state.layers.hubs) continue;
    const px = t.toX(n.x), py = t.toY(n.y);
    const off = disabledSet.has(n.id);
    if (n.kind === 'depot') {
      ctx.fillStyle = '#0F172A'; ctx.fillRect(px - 7, py - 7, 14, 14);
      ctx.strokeStyle = '#38BDF8'; ctx.lineWidth = 2; ctx.strokeRect(px - 7, py - 7, 14, 14);
    } else if (n.kind === 'station') {
      ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fillStyle = off ? '#475569' : '#F59E0B'; ctx.fill();
    } else if (n.kind === 'airport' || n.kind === 'transfer_hub' || n.kind === 'drone_hub') {
      ctx.fillStyle = off ? '#475569' : (n.kind === 'airport' ? '#0284c7' : (n.kind === 'drone_hub' ? '#8b5cf6' : '#0d9488'));
      ctx.fillRect(px - 6, py - 6, 12, 12);
    } else {
      ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.fillStyle = custColor[n.id] ?? '#38BDF8'; ctx.fill();
    }
    if (state.layers.contours && Number.isFinite(n.elevation_m)) {
      ctx.save();
      ctx.font = '600 9px JetBrains Mono, monospace';
      ctx.fillStyle = 'rgba(203, 213, 225, 0.85)';
      ctx.textAlign = 'center';
      ctx.fillText(`${Math.round(n.elevation_m)}m`, px, py + 17);
      ctx.restore();
    }
  }

  // Draw moving per-vehicle ID badges on Canvas with overlap fan-out & hit-testing rects
  const fleet = getFleetStateAtTime(state.problem, state.result, state.sim.timeMin)
    .filter((vs) => state.layers[vs.mode] !== false);
  const offsets = computeMarkerSpreadOffsets(
    fleet.map((vs) => ({ id: vs.id, px: t.toX(vs.x), py: t.toY(vs.y) })),
    50,
    30,
  );
  state.lastCanvasVehicleRects = [];
  for (const vs of fleet) {
    const off = offsets.get(vs.id) ?? { dx: 0, dy: 0 };
    const px = t.toX(vs.x) + off.dx, py = t.toY(vs.y) + off.dy;
    const isSel = state.selectedVehicleId === vs.id || state.highlightVehicleId === vs.id;
    ctx.save();
    ctx.fillStyle = 'rgba(9, 13, 22, 0.94)';
    ctx.strokeStyle = isSel ? '#f8fafc' : vs.color;
    ctx.lineWidth = isSel ? 2.5 : 1.8;
    const label = `${vs.icon} ${vs.id}`;
    ctx.font = '700 10px JetBrains Mono, monospace';
    const tw = ctx.measureText(label).width;
    const bw = tw + 14, bh = 21;
    ctx.beginPath();
    ctx.roundRect(px - bw / 2, py - bh / 2, bw, bh, 10);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#F8FAFC';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, px, py + 0.5);
    ctx.restore();
    state.lastCanvasVehicleRects.push({ id: vs.id, x: px - bw / 2, y: py - bh / 2, w: bw, h: bh });
  }
}

function findHitVehicle(mx, my) {
  const rects = state.lastCanvasVehicleRects ?? [];
  for (let i = rects.length - 1; i >= 0; i--) {
    const r = rects[i];
    if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) return r.id;
  }
  return null;
}

function findHitNode(mx, my) {
  const t = getTransform();
  let best = null, bd = 18;
  for (const n of getAllNodes()) {
    const d = Math.hypot(mx - t.toX(n.x), my - t.toY(n.y));
    if (d < bd) { bd = d; best = n; }
  }
  return best;
}

export function bindMapControls() {
  const canvas = el('routeCanvas');
  const tip = el('canvasTooltip');
  canvas?.addEventListener('mousemove', (e) => {
    if (!state.problem) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const hitVeh = findHitVehicle(mx, my);
    const hit = hitVeh ? null : findHitNode(mx, my);
    state.hoverNodeId = hit ? hit.id : null;
    canvas.style.cursor = hitVeh || hit ? 'pointer' : 'crosshair';
    if (hitVeh && tip) {
      tip.textContent = `${hitVeh} — click to inspect vehicle`;
      tip.style.left = `${mx + 12}px`;
      tip.style.top = `${my - 8}px`;
      tip.classList.remove('hidden');
    } else if (hit && tip) {
      tip.textContent = `${hit.name ?? hit.id} (${hit.kind})`;
      tip.style.left = `${mx + 12}px`;
      tip.style.top = `${my - 8}px`;
      tip.classList.remove('hidden');
    } else {
      tip?.classList.add('hidden');
    }
    drawCanvas();
  });
  canvas?.addEventListener('mouseleave', () => {
    state.hoverNodeId = null;
    tip?.classList.add('hidden');
  });
  canvas?.addEventListener('click', (e) => {
    if (!state.problem) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    if (state.tool === 'inspect') {
      const hitVeh = findHitVehicle(mx, my);
      if (hitVeh) {
        highlightAndInspectRoute(hitVeh, true);
        return;
      }
    }
    const t = getTransform();
    handleMapPlacement(t.fromX(mx), t.fromY(my), findHitNode(mx, my), null, null);
  });

  el('inspCloseBtn')?.addEventListener('click', closeMapInspector);
  el('clearRouteHighlightBtn')?.addEventListener('click', clearRouteHighlight);
  el('fitAllBtn')?.addEventListener('click', fitAllNodes);

  document.querySelectorAll('.basemap-btn').forEach((btn) => {
    btn.addEventListener('click', () => applyBasemap(btn.dataset.basemap));
  });
  el('modeCanvasBtn')?.addEventListener('click', () => setViewMode('canvas', false));

  document.querySelectorAll('#interactiveLegend [data-layer]').forEach((chip) => {
    chip.addEventListener('click', () => {
      const key = chip.dataset.layer;
      state.layers[key] = !state.layers[key];
      chip.classList.toggle('off', !state.layers[key]);
      if (key === 'heatmap' && el('chkHeatmap')) el('chkHeatmap').checked = state.layers.heatmap;
      renderActiveMap(false);
    });
  });

  const searchInput = el('mapSearchInput');
  const searchResults = el('mapSearchResults');
  function renderSearchDropdown(qRaw) {
    if (!searchResults || !state.problem) return;
    const q = qRaw.trim().toLowerCase();
    if (!q) { searchResults.classList.add('hidden'); return; }
    const hits = [];
    for (const v of state.problem.vehicles ?? []) {
      const hay = `${v.id} ${v.mode ?? ''}`.toLowerCase();
      if (hay.includes(q)) hits.push({ type: 'vehicle', id: v.id, label: `${MODE_META[v.mode]?.icon ?? ''} ${v.id}`, sub: v.mode ?? 'ev_truck' });
    }
    for (const n of getAllNodes()) {
      const hay = `${n.id} ${n.name ?? ''} ${n.kind}`.toLowerCase();
      if (hay.includes(q)) hits.push({ type: 'node', id: n.id, label: n.name ? `${n.name} (${n.id})` : n.id, sub: n.kind.replace('_', ' ') });
    }
    if (!hits.length) {
      searchResults.innerHTML = `<div class="px-3 py-2.5 text-xs text-slate-400">No matching stops or vehicles.</div>`;
    } else {
      searchResults.innerHTML = hits.slice(0, 12).map((h) => `
        <button type="button" data-sr-type="${h.type}" data-sr-id="${escapeHtml(h.id)}" class="w-full text-start px-3 py-2 hover:bg-slate-800 flex items-center justify-between gap-2 cursor-pointer">
          <span class="font-medium text-xs text-slate-100 truncate">${escapeHtml(h.label)}</span>
          <span class="font-mono text-[10px] text-slate-400 shrink-0">${escapeHtml(h.sub)}</span>
        </button>`).join('');
      searchResults.querySelectorAll('[data-sr-id]').forEach((b) => {
        b.addEventListener('click', () => {
          searchResults.classList.add('hidden');
          searchInput.value = '';
          if (b.dataset.srType === 'vehicle') highlightAndInspectRoute(b.dataset.srId, true);
          else jumpToNode(b.dataset.srId);
        });
      });
    }
    searchResults.classList.remove('hidden');
  }
  searchInput?.addEventListener('input', (e) => renderSearchDropdown(e.target.value));
  searchInput?.addEventListener('focus', (e) => renderSearchDropdown(e.target.value));
  document.addEventListener('click', (e) => {
    if (!searchResults?.contains(e.target) && e.target !== searchInput) searchResults?.classList.add('hidden');
  });
}
