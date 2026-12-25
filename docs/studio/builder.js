/**
 * NeuSolver 2.0 — World Scenario Builder & Independent Fleet Manager CRUD.
 * Allows building ANY global route (e.g. Tunis -> Tokyo), managing stops/hubs,
 * and customizing every individual vehicle with quick-add batch buttons.
 */

import {
  state,
  el,
  escapeHtml,
  toast,
  projectLatLon,
  isGeoProblem,
} from './state.js';

let _cbs = {
  onProblemReplaced: () => {},
  onProblemMutated: () => {},
  onSolveNow: () => {},
};

export function configureBuilderCallbacks(cbs) {
  _cbs = { ..._cbs, ...cbs };
}

function nextVehicleId(mode) {
  const prefix = mode === 'ice_truck' ? 'ICE' : (mode === 'cargo_plane' ? 'AIR' : (mode === 'drone' ? 'DRN' : 'EV'));
  const existing = new Set((state.problem?.vehicles ?? []).map((v) => v.id));
  let i = 1;
  while (existing.has(`${prefix}-${String(i).padStart(3, '0')}`)) i++;
  return `${prefix}-${String(i).padStart(3, '0')}`;
}

function pickHomeNodeForMode(mode) {
  const p = state.problem;
  if (!p) return null;
  if (mode === 'cargo_plane') {
    const air = (p.stations ?? []).find((s) => s.kind === 'airport');
    return air?.id ?? p.depot.id;
  }
  if (mode === 'drone') {
    const dhub = (p.stations ?? []).find((s) => s.kind === 'drone_hub');
    return dhub?.id ?? p.depot.id;
  }
  return p.depot.id;
}

export function addBatchVehicles(mode, count) {
  if (!state.problem) return;
  const p = state.problem;
  const maxRouteMin = Number(p.depot?.due_time ?? 14400);
  const addedIds = [];
  for (let i = 0; i < count; i++) {
    if (p.vehicles.length >= 40) {
      toast('Max fleet limit reached (40 vehicles)');
      break;
    }
    const id = nextVehicleId(mode);
    const home = pickHomeNodeForMode(mode);
    if (mode === 'ice_truck') {
      p.vehicles.push({
        id,
        mode: 'ice_truck',
        capacity: 120,
        battery_kwh: 800,
        initial_charge_kwh: 800,
        reserve_kwh: 60,
        consumption_kwh_per_km: 0.28,
        fuel_liters: 800,
        initial_fuel_liters: 800,
        reserve_fuel_liters: 60,
        fuel_l_per_100km: 28,
        speed_kmph: 80,
        max_route_minutes: maxRouteMin,
        fixed_cost_km: 90,
        home_node_id: home,
      });
    } else if (mode === 'cargo_plane') {
      p.vehicles.push({
        id,
        mode: 'cargo_plane',
        capacity: 220,
        battery_kwh: 68000,
        initial_charge_kwh: 68000,
        reserve_kwh: 6000,
        consumption_kwh_per_km: 3.1,
        fuel_liters: 68000,
        initial_fuel_liters: 68000,
        reserve_fuel_liters: 6000,
        jet_fuel_l_per_km: 3.1,
        speed_kmph: 840,
        cruise_speed_kmph: 840,
        max_range_km: 12000,
        turnaround_minutes: 45,
        max_route_minutes: maxRouteMin,
        fixed_cost_km: 180,
        home_node_id: home,
      });
    } else if (mode === 'drone') {
      p.vehicles.push({
        id,
        mode: 'drone',
        capacity: 12,
        battery_kwh: 6.5,
        initial_charge_kwh: 6.5,
        reserve_kwh: 0.6,
        consumption_kwh_per_km: 0.08,
        speed_kmph: 72,
        max_range_km: 55,
        cruise_altitude_m: 180,
        swap_minutes: 3,
        max_route_minutes: maxRouteMin,
        fixed_cost_km: 20,
        home_node_id: home,
      });
    } else {
      p.vehicles.push({
        id,
        mode: 'ev_truck',
        capacity: 100,
        battery_kwh: 320,
        initial_charge_kwh: 320,
        reserve_kwh: 20,
        consumption_kwh_per_km: 0.72,
        speed_kmph: 75,
        max_route_minutes: maxRouteMin,
        fixed_cost_km: 65,
        home_node_id: home,
      });
    }
    addedIds.push(id);
  }
  if (addedIds.length) {
    _cbs.onProblemMutated(`Added ${addedIds.length} ${mode.replace('_', ' ')}: ${addedIds.join(', ')}`);
    renderBuilderViews();
  }
}

export function addBatchStops(count = 10) {
  if (!state.problem) return;
  const p = state.problem;
  const depot = p.depot;
  const hasGeo = isGeoProblem(p);
  const maxRouteMin = Number(depot.due_time ?? 14400);
  let added = 0;
  for (let i = 0; i < count; i++) {
    if (p.customers.length >= 150) {
      toast('Max stops limit reached (150 customers)');
      break;
    }
    const idx = p.customers.length + 1;
    const id = `STOP_${idx}`;
    const ang = ((idx * 137.5) * Math.PI) / 180;
    const distScale = 0.06 + ((idx % 6) * 0.055);
    const stop = {
      id,
      name: `Stop ${idx}`,
      kind: 'customer',
      demand: 6 + (idx % 12),
      ready_time: 0,
      due_time: maxRouteMin,
      service_minutes: 10,
      elevation_m: depot.elevation_m ?? 20,
    };
    if (hasGeo) {
      stop.lat = Number((depot.lat + Math.sin(ang) * distScale).toFixed(4));
      stop.lon = Number((depot.lon + Math.cos(ang) * distScale).toFixed(4));
      const proj = projectLatLon(stop.lat, stop.lon, depot.lat, depot.lon);
      stop.x = proj.x;
      stop.y = proj.y;
    } else {
      stop.x = Number((depot.x + Math.sin(ang) * (8 + (idx % 5) * 6)).toFixed(2));
      stop.y = Number((depot.y + Math.cos(ang) * (8 + (idx % 5) * 6)).toFixed(2));
    }
    p.customers.push(stop);
    added++;
  }
  if (added) {
    _cbs.onProblemMutated(`Added ${added} delivery stops`);
    renderBuilderViews();
  }
}

export function addInfraHub(kind) {
  if (!state.problem) return;
  const p = state.problem;
  if (p.stations.length >= 80) {
    toast('Max infrastructure limit reached (80 hubs)');
    return;
  }
  const hasGeo = isGeoProblem(p);
  const idx = p.stations.length + 1;
  const prefix = kind === 'fuel_station' ? 'FUEL' : (kind === 'airport' ? 'APT' : (kind === 'drone_hub' ? 'DHUB' : (kind === 'transfer_hub' ? 'HUB' : 'CHG')));
  const lat = Number(el('bldInfraLat')?.value);
  const lon = Number(el('bldInfraLon')?.value);
  const name = el('bldInfraName')?.value?.trim() || `${prefix} ${idx}`;
  const st = {
    id: `${prefix}_${idx}`,
    name,
    kind,
    elevation_m: p.depot.elevation_m ?? 20,
  };
  if (hasGeo) {
    st.lat = Number.isFinite(lat) ? lat : Number((p.depot.lat + (idx % 4) * 0.08 - 0.1).toFixed(4));
    st.lon = Number.isFinite(lon) ? lon : Number((p.depot.lon + (idx % 4) * 0.09 - 0.1).toFixed(4));
    const proj = projectLatLon(st.lat, st.lon, p.depot.lat, p.depot.lon);
    st.x = proj.x;
    st.y = proj.y;
  } else {
    st.x = 20 + (idx % 5) * 12;
    st.y = 20 + (idx % 5) * 10;
  }
  if (kind === 'station') st.charging_power_kw = 150;
  if (kind === 'fuel_station') st.refuel_rate_lpm = 110;
  if (kind === 'airport') { st.turnaround_minutes = 45; st.refuel_rate_lpm = 2200; }
  if (kind === 'drone_hub') st.swap_minutes = 3;
  if (kind === 'transfer_hub') st.transfer_minutes = 25;
  p.stations.push(st);
  _cbs.onProblemMutated(`Added ${kind.replace('_', ' ')} ${st.id}`);
  renderBuilderViews();
}

export async function loadWorldCatalog() {
  try {
    const resp = await fetch('/v1/world_catalog');
    const data = await resp.json();
    state.worldCities = data.cities ?? [];
    populateCitySelects();
  } catch (err) {
    toast(`Could not load city catalog: ${err.message}`);
  }
}

function haversineKm(a, b) {
  const R = 6371.0088;
  const toRad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * toRad;
  const dLon = (b.lon - a.lon) * toRad;
  const lat1 = a.lat * toRad;
  const lat2 = b.lat * toRad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

export function updateRoutePreview() {
  const preview = el('bldRoutePreview');
  if (!preview) return;
  const origLat = Number(el('bldOrigLat')?.value);
  const origLon = Number(el('bldOrigLon')?.value);
  const destLat = Number(el('bldDestLat')?.value);
  const destLon = Number(el('bldDestLon')?.value);
  const origCity = Number.isFinite(origLat) && el('bldOrigLat')?.value && Number.isFinite(origLon) && el('bldOrigLon')?.value
    ? { name: el('bldOrigName')?.value?.trim() || 'Custom Origin', lat: origLat, lon: origLon }
    : state.worldCities.find((c) => c.id === (el('bldOriginSelect')?.value || state.builder.originId));
  const destCity = Number.isFinite(destLat) && el('bldDestLat')?.value && Number.isFinite(destLon) && el('bldDestLon')?.value
    ? { name: el('bldDestName')?.value?.trim() || 'Custom Dest', lat: destLat, lon: destLon }
    : state.worldCities.find((c) => c.id === (el('bldDestSelect')?.value || state.builder.destId));
  if (!origCity || !destCity) {
    preview.textContent = 'Select origin & destination to estimate corridor distance.';
    return;
  }
  const distKm = haversineKm(origCity, destCity);
  const airHrs = distKm / 840;
  const roadHrs = (distKm * 1.25) / 78;
  preview.innerHTML =
    `<span class="font-semibold text-white">${escapeHtml(origCity.name)} → ${escapeHtml(destCity.name)}</span>` +
    ` · <span class="font-mono text-sky-300 tabular-nums">${distKm.toFixed(0)} km</span> great-circle` +
    ` · <span class="font-mono text-slate-300 tabular-nums">~${airHrs.toFixed(1)}h air</span>` +
    (distKm < 3200 ? ` · <span class="font-mono text-slate-400 tabular-nums">~${roadHrs.toFixed(1)}h road</span>` : '');
}

function populateCitySelects() {
  const cities = state.worldCities;
  if (!cities.length) return;
  const opts = cities.map((c) => (
    `<option value="${escapeHtml(c.id)}">${escapeHtml(c.name)}, ${escapeHtml(c.country)} (${c.lat.toFixed(1)}, ${c.lon.toFixed(1)})</option>`
  )).join('');
  ['bldOriginSelect', 'bldDestSelect'].forEach((id) => {
    const sel = el(id);
    if (!sel) return;
    sel.innerHTML = opts;
  });
  if (el('bldOriginSelect')) el('bldOriginSelect').value = state.builder.originId;
  if (el('bldDestSelect')) el('bldDestSelect').value = state.builder.destId;
  updateRoutePreview();
}

export async function generateCorridorFromForm(autoSolve = true) {
  const origSel = el('bldOriginSelect')?.value || state.builder.originId;
  const destSel = el('bldDestSelect')?.value || state.builder.destId;
  const origCustomLat = el('bldOrigLat')?.value;
  const origCustomLon = el('bldOrigLon')?.value;
  const destCustomLat = el('bldDestLat')?.value;
  const destCustomLon = el('bldDestLon')?.value;

  const origin = origCustomLat && origCustomLon
    ? { id: 'CUSTOM_ORIG', name: el('bldOrigName')?.value?.trim() || 'Custom Origin', country: 'Custom', lat: Number(origCustomLat), lon: Number(origCustomLon) }
    : origSel;
  const destination = destCustomLat && destCustomLon
    ? { id: 'CUSTOM_DEST', name: el('bldDestName')?.value?.trim() || 'Custom Dest', country: 'Custom', lat: Number(destCustomLat), lon: Number(destCustomLon) }
    : destSel;

  const payload = {
    origin,
    destination,
    extraStops: Number(el('bldExtraStops')?.value ?? 6),
    fleetCounts: {
      ev_truck: Number(el('bldEvCount')?.value ?? 2),
      ice_truck: Number(el('bldIceCount')?.value ?? 1),
      cargo_plane: Number(el('bldAirCount')?.value ?? 1),
      drone: Number(el('bldDroneCount')?.value ?? 2),
    },
    seed: Number(el('bldSeed')?.value ?? 2026),
    ambientTempC: Number(el('tempRange')?.value ?? 18),
    windHeadwindKmh: Number(el('windRange')?.value ?? 10),
    includeHazards: Boolean(el('bldHazards')?.checked),
  };

  const btn = el('bldGenerateBtn');
  if (btn) { btn.disabled = true; btn.textContent = 'Generating…'; }
  try {
    const resp = await fetch('/v1/scenarios/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      toast(data.detail ?? 'Corridor generation failed');
      return;
    }
    const origName = typeof origin === 'object' ? origin.name : (state.worldCities.find((c) => c.id === origin)?.name ?? origin);
    const destName = typeof destination === 'object' ? destination.name : (state.worldCities.find((c) => c.id === destination)?.name ?? destination);
    state.activePresetId = `custom_${origName}_${destName}`.toLowerCase().replace(/[^a-z0-9_]+/g, '_');
    _cbs.onProblemReplaced(data.problem, `${origName} → ${destName}`, autoSolve);
    toast(`Built corridor: ${origName} → ${destName}`);
    renderBuilderViews();
  } catch (err) {
    toast(`Generate error: ${err.message}`);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Generate & Solve'; }
  }
}

export function renderBuilderViews() {
  const p = state.problem;
  if (!p) return;

  // Update summary chip inside Builder view
  const sum = el('bldSummary');
  if (sum) {
    sum.textContent = `${p.depot.name ?? p.depot.id} · ${p.customers.length} stops · ${p.stations.length} hubs · ${p.vehicles.length} vehicles`;
  }

  // Render editable Stops table inside Builder
  const stopsBody = el('bldStopsBody');
  if (stopsBody) {
    stopsBody.innerHTML = (p.customers ?? []).map((c, idx) => `
      <tr class="hover:bg-slate-800/60 border-b border-slate-800/70">
        <td class="px-2.5 py-1.5 font-mono text-[11px] font-semibold text-sky-300">${escapeHtml(c.id)}</td>
        <td class="px-2 py-1.5"><input data-stop-idx="${idx}" data-field="name" type="text" value="${escapeHtml(c.name ?? c.id)}" class="ns-input w-28 sm:w-36" /></td>
        <td class="px-2 py-1.5 font-mono text-[10px] text-slate-400 tabular-nums">${Number.isFinite(c.lat) ? `${c.lat.toFixed(3)}, ${c.lon.toFixed(3)}` : `${c.x}, ${c.y}`}</td>
        <td class="px-2 py-1.5"><input data-stop-idx="${idx}" data-field="demand" type="number" min="1" step="1" value="${c.demand}" class="ns-input w-16 text-end font-mono" /></td>
        <td class="px-2 py-1.5">
          <select data-stop-idx="${idx}" data-field="required_mode" class="ns-input text-[11px]">
            <option value="" ${!c.required_mode ? 'selected' : ''}>Any</option>
            <option value="ev_truck" ${c.required_mode === 'ev_truck' ? 'selected' : ''}>EV</option>
            <option value="ice_truck" ${c.required_mode === 'ice_truck' ? 'selected' : ''}>ICE</option>
            <option value="cargo_plane" ${c.required_mode === 'cargo_plane' ? 'selected' : ''}>AIR</option>
            <option value="drone" ${c.required_mode === 'drone' ? 'selected' : ''}>DRONE</option>
          </select>
        </td>
        <td class="px-2 py-1.5 text-end">
          <button type="button" data-del-stop="${idx}" class="text-xs text-rose-400 hover:text-rose-300 cursor-pointer px-1">Delete</button>
        </td>
      </tr>`).join('');

    stopsBody.querySelectorAll('[data-stop-idx]').forEach((inp) => {
      inp.addEventListener('change', () => {
        const c = p.customers[Number(inp.dataset.stopIdx)];
        if (!c) return;
        const field = inp.dataset.field;
        if (field === 'demand') c.demand = Math.max(1, Number(inp.value || 1));
        else if (field === 'required_mode') {
          if (inp.value) c.required_mode = inp.value;
          else delete c.required_mode;
        } else c[field] = inp.value;
        _cbs.onProblemMutated();
      });
    });
    stopsBody.querySelectorAll('[data-del-stop]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (p.customers.length <= 1) { toast('Keep at least 1 delivery stop'); return; }
        p.customers.splice(Number(btn.dataset.delStop), 1);
        _cbs.onProblemMutated('Removed stop');
        renderBuilderViews();
      });
    });
  }

  // Render editable Infrastructure list inside Builder
  const infraBody = el('bldInfraBody');
  if (infraBody) {
    infraBody.innerHTML = (p.stations ?? []).map((s, idx) => `
      <tr class="hover:bg-slate-800/60 border-b border-slate-800/70">
        <td class="px-2.5 py-1.5 font-mono text-[11px] font-semibold text-amber-300">${escapeHtml(s.id)}</td>
        <td class="px-2 py-1.5 text-slate-200">${escapeHtml(s.name ?? s.id)}</td>
        <td class="px-2 py-1.5 font-mono text-[10px] text-slate-400">${escapeHtml(s.kind)}</td>
        <td class="px-2 py-1.5 font-mono text-[10px] text-slate-400 tabular-nums">${Number.isFinite(s.lat) ? `${s.lat.toFixed(3)}, ${s.lon.toFixed(3)}` : `${s.x}, ${s.y}`}</td>
        <td class="px-2 py-1.5 text-end">
          <button type="button" data-del-infra="${idx}" class="text-xs text-rose-400 hover:text-rose-300 cursor-pointer px-1">Delete</button>
        </td>
      </tr>`).join('');
    infraBody.querySelectorAll('[data-del-infra]').forEach((btn) => {
      btn.addEventListener('click', () => {
        p.stations.splice(Number(btn.dataset.delInfra), 1);
        _cbs.onProblemMutated('Removed hub');
        renderBuilderViews();
      });
    });
  }
}

export function bindBuilderControls() {
  el('bldOriginSelect')?.addEventListener('change', (e) => { state.builder.originId = e.target.value; updateRoutePreview(); });
  el('bldDestSelect')?.addEventListener('change', (e) => { state.builder.destId = e.target.value; updateRoutePreview(); });
  ['bldOrigLat', 'bldOrigLon', 'bldDestLat', 'bldDestLon', 'bldOrigName', 'bldDestName'].forEach((id) => {
    el(id)?.addEventListener('input', updateRoutePreview);
  });
  el('bldSeed')?.addEventListener('input', (e) => {
    const val = e.target.value;
    state.builder.seed = Number(val || 2026);
    if (el('seedInput')) el('seedInput').value = val;
  });
  document.querySelectorAll('[data-corridor-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const [orig, dest] = btn.dataset.corridorPreset.split(':');
      ['bldOrigName', 'bldOrigLat', 'bldOrigLon', 'bldDestName', 'bldDestLat', 'bldDestLon'].forEach((id) => {
        if (el(id)) el(id).value = '';
      });
      state.builder.originId = orig;
      state.builder.destId = dest;
      if (el('bldOriginSelect')) el('bldOriginSelect').value = orig;
      if (el('bldDestSelect')) el('bldDestSelect').value = dest;
      updateRoutePreview();
      generateCorridorFromForm(true);
    });
  });
  el('bldGenerateBtn')?.addEventListener('click', () => generateCorridorFromForm(true));
  el('bldQuickAdd10StopsBtn')?.addEventListener('click', () => addBatchStops(10));
  el('bldAddStopBtn')?.addEventListener('click', () => {
    if (!state.problem) return;
    const p = state.problem;
    const lat = Number(el('bldStopLat')?.value);
    const lon = Number(el('bldStopLon')?.value);
    const name = el('bldStopName')?.value?.trim() || `Stop ${p.customers.length + 1}`;
    const demand = Math.max(1, Number(el('bldStopDemand')?.value ?? 10));
    const reqMode = el('bldStopMode')?.value || '';
    const stop = {
      id: `STOP_${p.customers.length + 1}`,
      name,
      kind: 'customer',
      demand,
      ready_time: 0,
      due_time: Number(p.depot.due_time ?? 14400),
      service_minutes: 12,
      elevation_m: p.depot.elevation_m ?? 20,
      ...(reqMode ? { required_mode: reqMode } : {}),
    };
    if (isGeoProblem(p)) {
      stop.lat = Number.isFinite(lat) ? lat : Number((p.depot.lat + 0.12).toFixed(4));
      stop.lon = Number.isFinite(lon) ? lon : Number((p.depot.lon + 0.12).toFixed(4));
      const proj = projectLatLon(stop.lat, stop.lon, p.depot.lat, p.depot.lon);
      stop.x = proj.x;
      stop.y = proj.y;
    } else {
      stop.x = 25;
      stop.y = 25;
    }
    p.customers.push(stop);
    _cbs.onProblemMutated(`Added stop ${stop.id}`);
    renderBuilderViews();
  });

  document.querySelectorAll('[data-add-infra]').forEach((b) => {
    b.addEventListener('click', () => addInfraHub(b.dataset.addInfra));
  });
  document.querySelectorAll('[data-quick-veh]').forEach((b) => {
    b.addEventListener('click', () => {
      const [mode, cnt] = b.dataset.quickVeh.split(':');
      addBatchVehicles(mode, Number(cnt));
    });
  });

  loadWorldCatalog();
}
