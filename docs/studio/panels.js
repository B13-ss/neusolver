import {
  MODE_META,
  MILP_PRESETS,
  state,
  el,
  escapeHtml,
  deepClone,
  toast,
  getAllNodes,
  getRouteStyle,
  getApiEndpoints,
  exportCsvManifest,
} from './state.js';
import { getFleetStateAtTime, getMaxSimulationTime, generateTimeTicks } from './simulation.js';
import { renderSocChart, renderConvergenceChart, renderLiveBanditChart, renderBenchmarkCharts, renderBenchPriors } from './charts.js';
import { jumpToNode, highlightAndInspectRoute, renderActiveMap } from './map-view.js';

let _switchViewCb = () => {};
let _fleetMutatedCb = () => {};
let _scrubTimeCb = () => {};

export function configurePanelCallbacks({ switchView, onFleetMutated, onScrubTime }) {
  if (switchView) _switchViewCb = switchView;
  if (onFleetMutated) _fleetMutatedCb = onFleetMutated;
  if (onScrubTime) _scrubTimeCb = onScrubTime;
}

export function renderHeaderSummary(res = state.result) {
  const sum = el('headerKpiSummary');
  if (!sum) return;
  if (!res || !Number.isFinite(res.objective_km_equivalent)) {
    sum.textContent = state.problem
      ? `${state.problem.customers.length} stops · ${state.problem.vehicles.length} vehicles`
      : 'Ready';
    return;
  }
  const audit = res.audit ?? { feasible: res.audit_valid, violations: res.audit_violations ?? [] };
  const status = res.status || (audit.feasible && res.unassigned_customers.length === 0 ? 'FEASIBLE' : (audit.feasible ? 'PARTIAL' : 'INFEASIBLE'));
  const statusCls = status === 'FEASIBLE'
    ? 'text-emerald-400 font-bold'
    : (status === 'PARTIAL' ? 'text-amber-400 font-bold' : 'text-rose-400 font-bold');
  sum.innerHTML =
    `<span class="font-mono tabular-nums text-white font-semibold">${res.objective_km_equivalent.toFixed(1)}</span> km eq. ` +
    `<span class="text-slate-600">·</span> <span class="font-mono tabular-nums text-slate-300">${res.total_distance_km.toFixed(1)} km</span> ` +
    `<span class="text-slate-600">·</span> <span class="font-mono tabular-nums text-slate-300">${res.vehicles_used} veh</span> ` +
    `<span class="text-slate-600">·</span> <span class="${statusCls}">${escapeHtml(status)}</span>`;
}

export function renderMapFloatingMetrics(res = state.result) {
  const objEl = el('kpiObj');
  const distEl = el('kpiDist');
  const energyEl = el('kpiEnergy');
  const auditEl = el('kpiAudit');
  if (!objEl || !res) return;

  const audit = res.audit ?? { feasible: res.audit_valid, violations: res.audit_violations ?? [] };
  const totalFuel = res.metadata?.total_fuel_liters ?? audit.recomputed_fuel_liters ?? 0;
  const totalCo2 = res.metadata?.total_co2_kg ?? audit.recomputed_co2_kg ?? 0;
  const evEnergy = Object.values(res.routes ?? {})
    .filter((r) => !['ice_truck', 'cargo_plane'].includes(r.mode))
    .reduce((s, r) => s + (r.energy_used_kwh ?? 0), 0);

  objEl.textContent = Number(res.objective_km_equivalent).toFixed(2);
  if (distEl) distEl.textContent = `${Number(res.total_distance_km).toFixed(1)} km`;
  if (energyEl) {
    energyEl.textContent = totalFuel > 0
      ? `${Number(totalFuel).toFixed(0)} L · ${Number(totalCo2).toFixed(0)} kg CO₂`
      : `${Number(audit.recomputed_energy_kwh ?? evEnergy).toFixed(1)} kWh`;
  }
  if (auditEl) {
    const status = res.status || (audit.feasible && res.unassigned_customers.length === 0 ? 'FEASIBLE' : (audit.feasible ? 'PARTIAL' : 'INFEASIBLE'));
    if (status === 'FEASIBLE') {
      auditEl.textContent = 'FEASIBLE';
      auditEl.className = 'font-mono font-bold text-emerald-400';
    } else if (status === 'PARTIAL') {
      auditEl.textContent = `PARTIAL (${res.unassigned_customers.length})`;
      auditEl.className = 'font-mono font-bold text-amber-400';
    } else {
      auditEl.textContent = `INFEASIBLE (${audit.violations?.length ?? 0})`;
      auditEl.className = 'font-mono font-bold text-rose-400';
    }
  }
}

export function renderRunComparison(cur = state.result, prev = state.previousResult) {
  const box = el('runComparisonCard');
  if (!box) return;
  if (!cur) {
    box.innerHTML = `<div class="text-[11px] text-slate-400">Run a solve to measure objective, runtime, and improvements.</div>`;
    return;
  }
  const meta = cur.metadata ?? {};
  const routingMs = meta.routing_ms ?? 0;
  const solveMs = meta.solve_ms ?? Math.round((cur.runtime_seconds ?? 0) * 1000);
  const impr = meta.improvements_count ?? 0;
  const limitTag = meta.time_limit_hit ? ' · TIME LIMIT' : '';
  const statusCls = cur.status === 'FEASIBLE' ? 'text-emerald-400' : (cur.status === 'PARTIAL' ? 'text-amber-400' : 'text-rose-400');

  let cmpHtml = '';
  if (prev && Number.isFinite(prev.objective_km_equivalent)) {
    const dObj = cur.objective_km_equivalent - prev.objective_km_equivalent;
    const dDist = cur.total_distance_km - prev.total_distance_km;
    const dMs = solveMs - (prev.metadata?.solve_ms ?? Math.round((prev.runtime_seconds ?? 0) * 1000));
    const dCls = dObj < -0.01 ? 'text-emerald-400' : (dObj > 0.01 ? 'text-rose-400' : 'text-slate-300');
    cmpHtml = `
      <div class="pt-1.5 mt-1.5 border-t border-slate-800 grid grid-cols-3 gap-1 font-mono text-[10px] tabular-nums" dir="ltr">
        <div class="flex flex-col"><span class="text-slate-500 text-[9px]">Δ Obj</span><strong class="${dCls} whitespace-nowrap">${dObj >= 0 ? '+' : ''}${dObj.toFixed(1)}</strong></div>
        <div class="flex flex-col"><span class="text-slate-500 text-[9px]">Δ Dist</span><strong class="text-slate-200 whitespace-nowrap">${dDist >= 0 ? '+' : ''}${dDist.toFixed(1)}</strong></div>
        <div class="flex flex-col"><span class="text-slate-500 text-[9px]">Δ ms</span><strong class="text-slate-200 whitespace-nowrap">${dMs >= 0 ? '+' : ''}${dMs}</strong></div>
      </div>`;
  }

  box.innerHTML = `
    <div class="flex items-center justify-between text-[11px] font-mono">
      <span class="font-bold ${statusCls}">${escapeHtml(cur.status ?? '—')}${limitTag}</span>
      <span class="text-slate-400">seed ${escapeHtml(meta.seed ?? '—')}</span>
    </div>
    <div class="grid grid-cols-2 gap-x-2 gap-y-0.5 mt-1 font-mono text-[10px] text-slate-300 tabular-nums">
      <span>Solve: <strong class="text-white">${solveMs} ms</strong></span>
      <span>Routing: <strong class="text-white">${routingMs} ms</strong></span>
      <span>Iters: <strong class="text-white">${cur.iterations ?? 0}</strong></span>
      <span>Improv: <strong class="text-sky-300">${impr}</strong></span>
    </div>${cmpHtml}`;
}

export function renderMissionList() {
  const wrap = el('missionListWrap');
  if (!wrap || !state.problem) return;

  const q = state.missionSearch.trim().toLowerCase();
  const mf = state.missionFilter || 'all';
  const res = state.result;
  const unassigned = res?.unassigned_customers ?? [];
  const violations = res?.audit?.violations ?? res?.audit_violations ?? [];

  let alertHtml = '';
  if (state.isDirty) {
    alertHtml += `<div class="rounded-lg border border-amber-500/45 bg-amber-950/35 px-2.5 py-2 text-[11px] text-amber-200 flex items-center justify-between gap-2">
      <span>Unsolved edits — click Run Solve to update routes.</span>
    </div>`;
  }
  if (res && (unassigned.length || violations.length)) {
    const items = [];
    unassigned.slice(0, 4).forEach((cid) => {
      items.push(`<button type="button" data-alert-node="${escapeHtml(cid)}" class="px-1.5 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/35 border border-rose-500/40 font-mono text-[10px] text-rose-200 cursor-pointer">${escapeHtml(cid)}</button>`);
    });
    alertHtml += `<div class="rounded-lg border border-rose-500/45 bg-rose-950/35 p-2.5 space-y-1.5">
      <div class="flex items-center justify-between text-[11px] font-semibold text-rose-200">
        <span>${unassigned.length ? `${unassigned.length} Unassigned` : ''}${unassigned.length && violations.length ? ' · ' : ''}${violations.length ? `${violations.length} Audit Issue${violations.length === 1 ? '' : 's'}` : ''}</span>
      </div>
      ${items.length ? `<div class="flex flex-wrap gap-1">${items.join('')}</div>` : ''}
      ${violations.length ? `<div class="font-mono text-[10px] text-rose-300 leading-snug">${escapeHtml(violations[0])}</div>` : ''}
    </div>`;
  }

  const fleet = getFleetStateAtTime(state.problem, res, state.sim.timeMin)
    .filter((vs) => {
      if (mf === 'en_route') return vs.status === 'en_route' || vs.status === 'serving' || vs.status === 'charging' || vs.status === 'refueling';
      if (mf !== 'all' && vs.mode !== mf) return false;
      return true;
    })
    .filter((vs) => !q || `${vs.id} ${vs.mode} ${vs.status} ${vs.destinationNodeId ?? ''}`.toLowerCase().includes(q));

  if (!fleet.length) {
    wrap.innerHTML = alertHtml + `<div class="text-xs text-slate-400 py-4 text-center">No vehicles match this filter.</div>`;
    wrap.querySelectorAll('[data-alert-node]').forEach((b) => b.addEventListener('click', () => jumpToNode(b.dataset.alertNode)));
    return;
  }

  wrap.innerHTML = alertHtml + fleet.map((vs) => {
    const isSel = state.selectedVehicleId === vs.id || state.highlightVehicleId === vs.id;
    const statusCls = vs.status === 'en_route'
      ? 'text-sky-300'
      : (vs.status === 'completed'
        ? 'text-emerald-400'
        : (vs.status === 'charging' || vs.status === 'refueling'
          ? 'text-amber-300'
          : 'text-slate-400'));
    return `
      <button type="button" data-mission-veh="${escapeHtml(vs.id)}" class="mission-card ${isSel ? 'is-selected' : ''}">
        <div class="flex items-center justify-between gap-2">
          <div class="flex items-center gap-2 min-w-0">
            <span class="text-base leading-none">${vs.icon}</span>
            <span class="font-mono text-xs font-bold text-slate-100 truncate">${escapeHtml(vs.id)}</span>
          </div>
          <span class="font-mono text-[10px] font-semibold uppercase ${statusCls}">${escapeHtml(vs.status.replace('_', ' '))}</span>
        </div>
        <div class="mt-2 flex items-center justify-between gap-2 text-[10px] font-mono text-slate-400 tabular-nums" dir="ltr">
          <span class="truncate">${escapeHtml(vs.fromNodeId ?? '—')} → ${escapeHtml(vs.toNodeId ?? '—')}</span>
          <span class="shrink-0">${vs.energyPct}% ${vs.energyUnit}</span>
        </div>
        <div class="mt-1.5 h-1.5 rounded-full bg-slate-800 overflow-hidden">
          <div class="h-full rounded-full" style="width:${vs.progressPct}%;background:${vs.color}"></div>
        </div>
      </button>`;
  }).join('');

  wrap.querySelectorAll('[data-alert-node]').forEach((b) => {
    b.addEventListener('click', () => jumpToNode(b.dataset.alertNode));
  });
  wrap.querySelectorAll('[data-mission-veh]').forEach((b) => {
    b.addEventListener('click', () => {
      highlightAndInspectRoute(b.dataset.missionVeh, true);
    });
  });
}

export function renderAirspaceTelemetry(res = state.result) {
  const asBadge = el('airspaceStatusBadge');
  if (!asBadge || !res) return;
  const audit = res.audit ?? { feasible: res.audit_valid, violations: res.audit_violations ?? [] };
  const totalFuel = res.metadata?.total_fuel_liters ?? audit.recomputed_fuel_liters ?? 0;
  const totalCo2 = res.metadata?.total_co2_kg ?? audit.recomputed_co2_kg ?? 0;
  const ar = res.metadata?.airspace_report;
  if (ar) {
    asBadge.textContent = ar.airspace_safe ? `Safe · ${ar.remaining_conflicts} conflicts` : `Breach (${ar.remaining_conflicts})`;
    asBadge.className = ar.airspace_safe
      ? 'font-mono text-[11px] font-semibold text-emerald-400 tabular-nums'
      : 'font-mono text-[11px] font-semibold text-rose-400 tabular-nums';
    el('teleHold').textContent = `Hold: ${ar.total_hold_minutes ?? 0} min`;
    el('teleResolved').textContent = `Resolved: ${ar.conflicts_resolved ?? 0}`;
    el('teleLevels').textContent = ar.active_flight_levels?.length
      ? `Flight levels: ${ar.active_flight_levels.join(' · ')}`
      : 'Flight levels: Ground only';
  }
  el('teleFuel').textContent = `Fuel: ${Number(totalFuel).toFixed(1)} L`;
  el('teleCo2').textContent = `CO₂: ${Number(totalCo2).toFixed(1)} kg`;
  const fm = res.metadata?.fleet_modes ?? {};
  el('teleModes').textContent = Object.keys(fm).length
    ? `Active fleet: ${Object.entries(fm).map(([k, v]) => `${v} ${k.replace('_', ' ')}`).join(' · ')}`
    : 'Active fleet: —';
  const rProv = res.metadata?.routing_provider ?? 'haversine';
  const rFb = res.metadata?.routing_fallback_used ? ' (fallback)' : '';
  el('teleRouting').textContent = `Routing: ${rProv.toUpperCase()}${rFb} (${res.metadata?.routing_ms ?? 0} ms) · Handoffs: ${(res.metadata?.intermodal_handoffs ?? []).length} · Tandem: ${(res.metadata?.tandem_sync_events ?? []).length}`;

  const vbox = el('auditViolationsBox');
  if (vbox) {
    if (audit.violations?.length) {
      vbox.classList.remove('hidden');
      vbox.innerHTML = `<div class="font-semibold">Audit Violations</div>` + audit.violations.slice(0, 6).map((v) => `<div>· ${escapeHtml(v)}</div>`).join('');
    } else {
      vbox.classList.add('hidden');
    }
  }
}

export function renderRiskParetoCard() {
  const cvarEl = el('cvarBadge');
  const statsEl = el('riskSummaryStats');
  const listEl = el('paretoPathsList');
  if (!cvarEl || !statsEl || !listEl) return;
  const g = state.guidance;
  const rs = state.result?.metadata?.risk_summary;
  if (!g && !rs) {
    cvarEl.textContent = 'CVaR90: —';
    statsEl.innerHTML = '<span>Epistemic σ: —</span><span>Storm Arcs: —</span>';
    listEl.textContent = 'Run "Analyze Risk & Pareto" to inspect non-dominated paths.';
    return;
  }
  const cvar = g?.cvar_90 ?? rs?.cvar_90 ?? 0;
  const meanEpi = g?.mean_epistemic_std ?? rs?.mean_epistemic_std ?? 0;
  const zones = g?.tracked_storm_corridors ?? rs?.tracked_storm_corridors ?? 0;
  cvarEl.textContent = `CVaR90: ${Number(cvar).toFixed(3)}`;
  statsEl.innerHTML = `<span>Epistemic σ: ${Number(meanEpi).toFixed(4)}</span><span>Storm Arcs: ${zones}</span>`;
  if (g?.pareto_advice) {
    const custId = state.selectedNodeId && g.pareto_advice[state.selectedNodeId]
      ? state.selectedNodeId
      : Object.keys(g.pareto_advice)[0];
    const paths = g.pareto_advice[custId] ?? [];
    if (paths.length) {
      listEl.innerHTML = `<div class="text-slate-100 font-semibold mb-1">Depot → ${escapeHtml(custId)} (${paths.length})</div>` +
        paths.slice(0, 4).map((p, i) => `
          <div class="p-2 rounded-md bg-slate-950/60 border border-slate-800 flex items-center justify-between gap-2">
            <span class="truncate text-slate-200">#${i + 1} ${escapeHtml(p.node_ids.join('→'))}</span>
            <span class="whitespace-nowrap text-slate-400">${p.time_min.toFixed(0)}m · ${p.energy_kwh.toFixed(1)}kWh</span>
          </div>`).join('');
    }
  }
}

export function updateTimelinePlayhead() {
  const maxT = Math.max(1, state.sim.maxTimeMin || getMaxSimulationTime(state.result));
  const pct = Math.max(0, Math.min(100, (state.sim.timeMin / maxT) * 100));
  document.querySelectorAll('.sim-playhead').forEach((ph) => {
    ph.style.left = `${pct}%`;
  });
}

export function renderRouteTimeline(res = state.result) {
  const wrap = el('routeTimelineWrap');
  if (!wrap) return;
  const routes = Object.entries(res?.routes ?? {});
  if (!routes.length) {
    wrap.innerHTML = `<div class="text-xs text-slate-400 py-2">Run a solve to display proportional fleet route timelines.</div>`;
    return;
  }
  const maxTime = getMaxSimulationTime(res);
  const phPct = Math.max(0, Math.min(100, (state.sim.timeMin / Math.max(maxTime, 1)) * 100));
  const ticks = generateTimeTicks(maxTime, 6);

  const axisHtml = `
    <div class="flex items-center gap-3 pb-1">
      <span class="w-28 shrink-0 font-mono text-[10px] text-slate-500">Click bar to scrub</span>
      <div class="relative flex-1 h-4 border-b border-slate-800" dir="ltr">
        ${ticks.map((tk, i) => `<span class="gantt-tick${i > 0 && i < ticks.length - 1 ? ' gantt-tick-mid' : ''}" style="left:${tk.pct}%;transform:${i === 0 ? 'translateX(0)' : (i === ticks.length - 1 ? 'translateX(-100%)' : 'translateX(-50%)')}">${escapeHtml(tk.label)}</span>`).join('')}
      </div>
      <span class="w-16 shrink-0 text-end font-mono text-[10px] text-slate-500">Dist</span>
    </div>`;

  wrap.innerHTML = axisHtml + routes.map(([vid, r], idx) => {
    const st = getRouteStyle(r, idx);
    const events = r.events ?? [];
    const segs = [];
    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      if (i > 0) {
        const prevDep = Number(events[i - 1].departure_min ?? 0);
        const arr = Number(ev.arrival_min ?? prevDep);
        if (arr > prevDep) {
          const leftPct = (prevDep / maxTime) * 100;
          const wPct = Math.max(0.6, ((arr - prevDep) / maxTime) * 100);
          segs.push(`<div class="timeline-seg" data-tl-veh="${escapeHtml(vid)}" data-tl-node="${escapeHtml(ev.node_id)}" title="${escapeHtml(events[i - 1].node_id)} → ${escapeHtml(ev.node_id)} (${(arr - prevDep).toFixed(1)}m)" style="left:${leftPct}%;width:${wPct}%;background:${st.color};opacity:0.46"></div>`);
        }
      }
      const arr = Number(ev.arrival_min ?? 0);
      const dep = Number(ev.departure_min ?? arr);
      const dur = Math.max(0, dep - arr);
      if (dur > 0.1 || i === 0 || i === events.length - 1) {
        const leftPct = (arr / maxTime) * 100;
        const wPct = Math.max(0.9, (dur / maxTime) * 100);
        const isService = ['charge', 'refuel', 'airport_stop', 'battery_swap', 'transfer_hub'].includes(ev.kind);
        segs.push(`<div class="timeline-seg" data-tl-veh="${escapeHtml(vid)}" data-tl-node="${escapeHtml(ev.node_id)}" title="${escapeHtml(ev.node_id)} (${escapeHtml(ev.kind)})" style="left:${leftPct}%;width:${wPct}%;background:${isService ? '#f59e0b' : st.color}"></div>`);
      }
    }
    const isActive = vid === state.selectedVehicleId;
    return `
      <div class="flex items-center gap-3">
        <button type="button" data-tl-select="${escapeHtml(vid)}" class="w-28 shrink-0 text-start font-mono text-[11px] font-semibold truncate cursor-pointer ${isActive ? 'text-sky-300' : 'text-slate-200 hover:text-sky-300'}">
          ${st.icon} ${escapeHtml(vid)}
        </button>
        <div class="timeline-track flex-1 cursor-ew-resize" data-tl-track="1" dir="ltr">${segs.join('')}<div class="sim-playhead" style="left:${phPct}%"></div></div>
        <span class="w-16 shrink-0 text-end font-mono text-[10px] text-slate-400 tabular-nums">${Number(r.distance_km ?? 0).toFixed(0)} km</span>
      </div>`;
  }).join('');

  wrap.querySelectorAll('[data-tl-select]').forEach((b) => {
    b.addEventListener('click', () => {
      state.selectedVehicleId = b.dataset.tlSelect;
      renderVehicleControls(state.result);
      highlightAndInspectRoute(b.dataset.tlSelect, true);
    });
  });
  wrap.querySelectorAll('[data-tl-track]').forEach((track) => {
    track.addEventListener('click', (e) => {
      const rect = track.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      _scrubTimeCb(frac * maxTime);
    });
  });
  wrap.querySelectorAll('[data-tl-node]').forEach((seg) => {
    seg.addEventListener('click', (e) => {
      e.stopPropagation();
      state.selectedVehicleId = seg.dataset.tlVeh;
      jumpToNode(seg.dataset.tlNode);
    });
  });
}

export function renderVehicleControls(res = state.result) {
  const vids = Object.keys(res?.routes ?? {});
  const sel = el('vehicleSelect');
  const tabs = el('routeTabs');
  const body = el('scheduleBody');
  if (!sel || !tabs || !body) return;
  if (!vids.length) {
    sel.innerHTML = '<option>None</option>';
    tabs.innerHTML = '';
    body.innerHTML = '<tr><td colspan="10" class="px-4 py-6 text-center font-sans text-slate-400">Run a solve to populate the stop manifest.</td></tr>';
    renderRouteTimeline(res);
    return;
  }
  if (!state.selectedVehicleId || !vids.includes(state.selectedVehicleId)) state.selectedVehicleId = vids[0];
  sel.innerHTML = vids.map((v) => {
    const m = res.routes[v]?.mode ?? 'ev_truck';
    return `<option value="${escapeHtml(v)}">${escapeHtml(v)} (${MODE_META[m]?.label ?? m})</option>`;
  }).join('');
  sel.value = state.selectedVehicleId;
  sel.onchange = () => {
    state.selectedVehicleId = sel.value;
    renderVehicleDetails(res);
    renderRouteTimeline(res);
    renderActiveMap(false);
  };

  tabs.innerHTML = vids.map((v, i) => {
    const st = getRouteStyle(res.routes[v], i);
    const active = v === state.selectedVehicleId;
    return `<button type="button" data-vid="${escapeHtml(v)}" class="px-2.5 py-1 rounded-md text-[11px] font-mono border cursor-pointer ${active ? 'bg-sky-400 text-slate-950 border-sky-400 font-bold' : 'bg-slate-900 text-slate-200 border-slate-700 hover:border-slate-500'}">${st.icon} ${escapeHtml(v)}</button>`;
  }).join('');
  tabs.querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      state.selectedVehicleId = b.dataset.vid;
      sel.value = b.dataset.vid;
      renderVehicleControls(res);
      renderActiveMap(false);
    });
  });
  renderVehicleDetails(res);
  renderRouteTimeline(res);
}

export function renderVehicleDetails(res = state.result) {
  const r = res?.routes?.[state.selectedVehicleId];
  const body = el('scheduleBody');
  const sub = el('scheduleSub');
  if (!r || !body) return;
  const isFuel = r.mode === 'ice_truck' || r.mode === 'cargo_plane';
  if (sub) {
    sub.textContent = `${state.selectedVehicleId} [${r.mode ?? 'ev_truck'}]: ${r.customer_order.length} stops · ${r.distance_km} km · travel ${r.drive_minutes}m`;
  }
  body.innerHTML = (r.events ?? []).map((ev, i) => `
    <tr class="hover:bg-slate-800/60 cursor-pointer" data-row-node="${escapeHtml(ev.node_id)}">
      <td class="px-3 py-1.5 text-slate-400">${i}</td>
      <td class="px-3 py-1.5 font-semibold text-slate-100">${escapeHtml(ev.node_id)}</td>
      <td class="px-3 py-1.5 font-sans ${['charge', 'refuel', 'airport_stop', 'battery_swap', 'transfer_hub'].includes(ev.kind) ? 'text-amber-400 font-semibold' : 'text-slate-300'}">${escapeHtml(ev.kind)}${ev.sync_role ? ` <span class="text-[10px] font-mono text-teal-400">${escapeHtml(ev.sync_role)}</span>` : ''}</td>
      <td class="px-3 py-1.5 text-end">${Number(ev.arrival_min).toFixed(1)}</td>
      <td class="px-3 py-1.5 text-end">${Number(ev.departure_min).toFixed(1)}</td>
      <td class="px-3 py-1.5 text-end">${Number(ev.battery_arrival_kwh).toFixed(1)}${isFuel ? ' L' : ''}</td>
      <td class="px-3 py-1.5 text-end">${Number(ev.battery_departure_kwh).toFixed(1)}${isFuel ? ' L' : ''}</td>
      <td class="px-3 py-1.5 text-end">${Number(ev.load_after).toFixed(1)}</td>
      <td class="px-3 py-1.5 text-end text-sky-400">${escapeHtml(ev.flight_level ?? (ev.altitude_m ? `${ev.altitude_m}m` : '—'))}</td>
      <td class="px-3 py-1.5 text-end">${Number(ev.elevation_m ?? 0).toFixed(0)}</td>
    </tr>`).join('');
  body.querySelectorAll('[data-row-node]').forEach((row) => {
    row.addEventListener('click', () => jumpToNode(row.dataset.rowNode));
  });
  renderSocChart(r);
}

export function updateResultUI(res) {
  renderHeaderSummary(res);
  renderMapFloatingMetrics(res);
  renderRunComparison(res, state.previousResult);
  renderMissionList();
  renderAirspaceTelemetry(res);
  renderRiskParetoCard();
  renderConvergenceChart(res.metadata?.convergence ?? state.liveConvergence);
  renderLiveBanditChart(res.metadata?.operator_stats ?? []);
  renderVehicleControls(res);
  renderFleetView();
}

export function renderFleetView() {
  const nodesBody = el('fleetNodesBody');
  const vehBody = el('fleetVehiclesBody');
  if (!nodesBody || !vehBody || !state.problem) return;

  const q = state.fleetSearch.trim().toLowerCase();
  const kindFilter = state.fleetFilterKind;
  const disabledSet = new Set(state.problem.hazards?.disabled_stations ?? []);
  const unassignedSet = new Set(state.result?.unassigned_customers ?? []);

  // Editable Independent Fleet Vehicles Table
  const homeOptions = [state.problem.depot, ...(state.problem.stations ?? [])].map((n) => n.id);
  vehBody.innerHTML = (state.problem.vehicles ?? []).map((v, idx) => {
    const r = state.result?.routes?.[v.id];
    const mode = v.mode ?? 'ev_truck';
    const isFuel = mode === 'ice_truck' || mode === 'cargo_plane';
    const energyVal = isFuel ? (v.fuel_liters ?? v.battery_kwh ?? 600) : (v.battery_kwh ?? 240);
    const speedVal = mode === 'cargo_plane' ? (v.cruise_speed_kmph ?? v.speed_kmph ?? 840) : (v.speed_kmph ?? 75);
    const activeTxt = r ? `${r.customer_order.length} stops · ${Number(r.distance_km ?? 0).toFixed(0)} km` : 'Idle';

    return `<tr class="hover:bg-slate-800/50 border-b border-slate-800/70">
      <td class="px-3 py-2 font-mono font-bold text-slate-100 whitespace-nowrap">${MODE_META[mode]?.icon ?? ''} ${escapeHtml(v.id)}</td>
      <td class="px-2 py-2">
        <select data-veh-idx="${idx}" data-vfield="mode" class="ns-input text-[11px]">
          <option value="ev_truck" ${mode === 'ev_truck' ? 'selected' : ''}>EV Truck</option>
          <option value="ice_truck" ${mode === 'ice_truck' ? 'selected' : ''}>ICE Truck</option>
          <option value="cargo_plane" ${mode === 'cargo_plane' ? 'selected' : ''}>Cargo Plane</option>
          <option value="drone" ${mode === 'drone' ? 'selected' : ''}>Drone</option>
        </select>
      </td>
      <td class="px-2 py-2"><input data-veh-idx="${idx}" data-vfield="capacity" type="number" min="1" value="${v.capacity ?? 100}" class="ns-input w-16 text-end font-mono" /></td>
      <td class="px-2 py-2"><input data-veh-idx="${idx}" data-vfield="speed" type="number" min="10" value="${speedVal}" class="ns-input w-16 text-end font-mono" /></td>
      <td class="px-2 py-2"><input data-veh-idx="${idx}" data-vfield="energy" type="number" min="1" value="${energyVal}" class="ns-input w-20 text-end font-mono" title="${isFuel ? 'Fuel (L)' : 'Battery (kWh)'}" /></td>
      <td class="px-2 py-2"><input data-veh-idx="${idx}" data-vfield="max_range_km" type="number" min="0" value="${v.max_range_km ?? ''}" placeholder="—" class="ns-input w-20 text-end font-mono" /></td>
      <td class="px-2 py-2">
        <select data-veh-idx="${idx}" data-vfield="home_node_id" class="ns-input text-[10px] font-mono max-w-[120px]">
          ${homeOptions.map((nid) => `<option value="${escapeHtml(nid)}" ${(v.home_node_id ?? state.problem.depot.id) === nid ? 'selected' : ''}>${escapeHtml(nid)}</option>`).join('')}
        </select>
      </td>
      <td class="px-2 py-2 font-mono text-[10px] text-slate-400 whitespace-nowrap">${escapeHtml(activeTxt)}</td>
      <td class="px-3 py-2 text-end whitespace-nowrap space-x-2">
        ${r ? `<button type="button" data-fleet-route="${escapeHtml(v.id)}" class="text-xs font-semibold text-sky-400 hover:underline cursor-pointer">Route</button>` : ''}
        <button type="button" data-del-veh="${idx}" class="text-xs text-rose-400 hover:text-rose-300 cursor-pointer">Del</button>
      </td>
    </tr>`;
  }).join('');

  vehBody.querySelectorAll('[data-veh-idx]').forEach((inp) => {
    inp.addEventListener('change', () => {
      const v = state.problem.vehicles[Number(inp.dataset.vehIdx)];
      if (!v) return;
      const f = inp.dataset.vfield;
      if (f === 'mode') {
        const nextMode = inp.value;
        const p = state.problem;
        const pickHome = (m) => {
          if (m === 'cargo_plane') return (p.stations ?? []).find((s) => s.kind === 'airport')?.id ?? p.depot.id;
          if (m === 'drone') return (p.stations ?? []).find((s) => s.kind === 'drone_hub')?.id ?? p.depot.id;
          return p.depot.id;
        };
        const MODE_DEFAULTS = {
          ev_truck: { capacity: 100, battery_kwh: 320, initial_charge_kwh: 320, reserve_kwh: 20, consumption_kwh_per_km: 0.72, speed_kmph: 75, fixed_cost_km: 65 },
          ice_truck: { capacity: 120, battery_kwh: 800, initial_charge_kwh: 800, reserve_kwh: 60, consumption_kwh_per_km: 0.28, fuel_liters: 800, initial_fuel_liters: 800, reserve_fuel_liters: 60, fuel_l_per_100km: 28, speed_kmph: 80, fixed_cost_km: 90 },
          cargo_plane: { capacity: 220, battery_kwh: 68000, initial_charge_kwh: 68000, reserve_kwh: 6000, consumption_kwh_per_km: 3.1, fuel_liters: 68000, initial_fuel_liters: 68000, reserve_fuel_liters: 6000, jet_fuel_l_per_km: 3.1, speed_kmph: 840, cruise_speed_kmph: 840, max_range_km: 12000, turnaround_minutes: 45, fixed_cost_km: 180 },
          drone: { capacity: 12, battery_kwh: 6.5, initial_charge_kwh: 6.5, reserve_kwh: 0.6, consumption_kwh_per_km: 0.08, speed_kmph: 72, max_range_km: 55, cruise_altitude_m: 180, swap_minutes: 3, fixed_cost_km: 20 },
        };
        delete v.fuel_liters;
        delete v.initial_fuel_liters;
        delete v.reserve_fuel_liters;
        delete v.fuel_l_per_100km;
        delete v.jet_fuel_l_per_km;
        delete v.cruise_speed_kmph;
        delete v.max_range_km;
        delete v.cruise_altitude_m;
        Object.assign(v, { mode: nextMode, home_node_id: pickHome(nextMode) }, MODE_DEFAULTS[nextMode] ?? MODE_DEFAULTS.ev_truck);
        _fleetMutatedCb(`Switched ${v.id} to ${MODE_META[nextMode]?.label ?? nextMode} with realistic defaults`);
        renderFleetView();
        return;
      } else if (f === 'capacity') v.capacity = Math.max(1, Number(inp.value || 1));
      else if (f === 'speed') {
        const s = Math.max(10, Number(inp.value || 70));
        v.speed_kmph = s;
        if (v.mode === 'cargo_plane') v.cruise_speed_kmph = s;
      } else if (f === 'energy') {
        const e = Math.max(1, Number(inp.value || 100));
        v.battery_kwh = e;
        v.initial_charge_kwh = e;
        if (v.mode === 'ice_truck' || v.mode === 'cargo_plane') {
          v.fuel_liters = e;
          v.initial_fuel_liters = e;
        }
      } else if (f === 'max_range_km') {
        const r = Number(inp.value);
        if (r > 0) v.max_range_km = r;
        else delete v.max_range_km;
      } else if (f === 'home_node_id') {
        v.home_node_id = inp.value;
      }
      _fleetMutatedCb(`Updated ${v.id}`);
    });
  });

  vehBody.querySelectorAll('[data-del-veh]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (state.problem.vehicles.length <= 1) { toast('Keep at least 1 vehicle in the fleet'); return; }
      const removed = state.problem.vehicles.splice(Number(btn.dataset.delVeh), 1)[0];
      _fleetMutatedCb(`Removed ${removed?.id ?? 'vehicle'}`);
      renderFleetView();
    });
  });

  vehBody.querySelectorAll('[data-fleet-route]').forEach((b) => {
    b.addEventListener('click', () => {
      _switchViewCb('workbench');
      setTimeout(() => highlightAndInspectRoute(b.dataset.fleetRoute, true), 60);
    });
  });

  // Stops & Hubs Grid
  const nodes = getAllNodes().filter((n) => {
    if (kindFilter !== 'all' && n.kind !== kindFilter) return false;
    if (!q) return true;
    return `${n.id} ${n.name ?? ''} ${n.kind}`.toLowerCase().includes(q);
  });

  if (!nodes.length) {
    nodesBody.innerHTML = `<tr><td colspan="6" class="px-4 py-8 text-center text-slate-400">No stops match this filter.</td></tr>`;
  } else {
    nodesBody.innerHTML = nodes.map((n) => {
      const pos = Number.isFinite(n.lat) && Number.isFinite(n.lon)
        ? `${n.lat.toFixed(3)}, ${n.lon.toFixed(3)}`
        : `${n.x}, ${n.y}`;
      const statusTxt = disabledSet.has(n.id)
        ? '<span class="text-rose-400 font-semibold">Offline</span>'
        : (n.kind === 'customer' && unassignedSet.has(n.id)
          ? '<span class="text-rose-400 font-semibold">Unassigned</span>'
          : '<span class="text-emerald-400">Ready</span>');
      const spec = n.kind === 'customer'
        ? `d=${n.demand} · TW [${n.ready_time}, ${n.due_time}]`
        : (n.kind === 'station' ? `${n.charging_power_kw} kW` : (n.kind === 'fuel_station' ? `${n.refuel_rate_lpm ?? 80} L/min` : (n.kind === 'airport' ? `Turnaround ${n.turnaround_minutes ?? 60}m` : (n.kind === 'transfer_hub' ? `Handoff ${n.transfer_minutes ?? 25}m` : 'Hub'))));
      return `<tr class="hover:bg-slate-800/50 border-b border-slate-800/60">
        <td class="px-4 py-2.5 font-mono font-semibold text-slate-100">${escapeHtml(n.id)}</td>
        <td class="px-4 py-2.5 text-slate-200">${escapeHtml(n.name ?? '—')}</td>
        <td class="px-4 py-2.5 font-mono text-[11px] text-slate-400">${escapeHtml(n.kind.replace('_', ' '))}</td>
        <td class="px-4 py-2.5 font-mono text-[11px] text-slate-400 tabular-nums">${escapeHtml(pos)}</td>
        <td class="px-4 py-2.5 text-xs text-slate-300 tabular-nums">${escapeHtml(spec)}</td>
        <td class="px-4 py-2.5 text-end whitespace-nowrap">
          <span class="me-3 text-[11px]">${statusTxt}</span>
          <button type="button" data-fleet-locate="${escapeHtml(n.id)}" class="text-xs font-semibold text-sky-400 hover:underline cursor-pointer">Locate</button>
        </td>
      </tr>`;
    }).join('');
    nodesBody.querySelectorAll('[data-fleet-locate]').forEach((b) => {
      b.addEventListener('click', () => {
        _switchViewCb('workbench');
        setTimeout(() => jumpToNode(b.dataset.fleetLocate), 60);
      });
    });
  }
}

// ======================== MILP STUDIO ========================
export function renderMilpEditor() {
  const wrap = el('milpMatrixWrap');
  const senseEl = el('milpSense');
  if (!wrap || !senseEl) return;
  const m = state.milp;
  const n = m.objective.length;
  senseEl.value = m.sense;
  let html = `<table class="w-full text-xs font-mono"><thead><tr class="text-slate-400"><th class="text-start pe-2 py-1">Row</th>`;
  for (let i = 0; i < n; i++) html += `<th class="px-1 py-1 text-center">x${i}</th>`;
  html += `<th class="px-2 py-1">Sense</th><th class="px-2 py-1">RHS</th><th></th></tr></thead><tbody class="divide-y divide-slate-800">`;
  html += `<tr class="bg-slate-900/80"><td class="pe-2 py-2 font-semibold text-sky-400">Obj</td>`;
  for (let i = 0; i < n; i++) {
    html += `<td class="px-1 py-1.5"><input data-obj="${i}" type="number" step="any" value="${m.objective[i]}" class="ns-input w-16 text-end" /></td>`;
  }
  html += `<td colspan="3" class="px-2 py-1 text-slate-400 font-sans">x ∈ {0, 1}</td></tr>`;
  m.constraints.forEach((con, ci) => {
    html += `<tr><td class="pe-2 py-2 text-slate-400">C${ci + 1}</td>`;
    for (let i = 0; i < n; i++) {
      html += `<td class="px-1 py-1.5"><input data-con="${ci}" data-var="${i}" type="number" step="any" value="${con.coeffs[i] ?? 0}" class="ns-input w-16 text-end" /></td>`;
    }
    html += `<td class="px-1 py-1.5"><select data-sense="${ci}" class="ns-input">
      <option value="<=" ${con.sense === '<=' ? 'selected' : ''}>&lt;=</option>
      <option value=">=" ${con.sense === '>=' ? 'selected' : ''}>&gt;=</option>
      <option value="==" ${con.sense === '==' ? 'selected' : ''}>==</option>
    </select></td>
    <td class="px-1 py-1.5"><input data-rhs="${ci}" type="number" step="any" value="${con.rhs}" class="ns-input w-16 text-end" /></td>
    <td class="px-1 py-1.5"><button data-del-con="${ci}" type="button" class="text-slate-400 hover:text-rose-400 px-1 cursor-pointer">×</button></td></tr>`;
  });
  html += `</tbody></table>`;
  wrap.innerHTML = html;
  wrap.querySelectorAll('[data-obj]').forEach((inp) => inp.addEventListener('input', () => { m.objective[+inp.dataset.obj] = Number(inp.value || 0); }));
  wrap.querySelectorAll('[data-con]').forEach((inp) => inp.addEventListener('input', () => { m.constraints[+inp.dataset.con].coeffs[+inp.dataset.var] = Number(inp.value || 0); }));
  wrap.querySelectorAll('[data-sense]').forEach((s) => s.addEventListener('change', () => { m.constraints[+s.dataset.sense].sense = s.value; }));
  wrap.querySelectorAll('[data-rhs]').forEach((inp) => inp.addEventListener('input', () => { m.constraints[+inp.dataset.rhs].rhs = Number(inp.value || 0); }));
  wrap.querySelectorAll('[data-del-con]').forEach((b) => b.addEventListener('click', () => { m.constraints.splice(+b.dataset.delCon, 1); renderMilpEditor(); }));
}

export async function solveMilpUI() {
  const m = state.milp;
  const resp = await fetch('/v1/solve_milp', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ objective: m.objective, sense: m.sense, constraints: m.constraints, vtypes: m.objective.map(() => 'B') }),
  });
  const data = await resp.json();
  if (!resp.ok) { toast(data.detail ?? 'MILP failed'); return; }
  el('milpStatus').textContent = data.status;
  el('milpStatus').className = `font-display text-lg font-bold mt-0.5 ${data.status === 'OPTIMAL' ? 'text-emerald-400' : 'text-rose-400'}`;
  el('milpObj').textContent = data.objective ?? '—';
  el('milpNodes').textContent = data.nodes_explored ?? '—';
  el('milpTime').textContent = data.runtime_ms ?? '—';
  el('milpVector').innerHTML = data.x
    ? data.x.map((v, i) => `<span class="px-2.5 py-1.5 rounded-lg border ${v === 1 ? 'bg-sky-400 text-slate-950 border-sky-400 font-bold' : 'bg-slate-900 text-slate-400 border-slate-700'}">x${i} = ${v}</span>`).join('')
    : 'No feasible assignment found.';
}

// ======================== BENCHMARKS ========================
export async function loadBenchmarks() {
  const resp = await fetch('/v1/benchmarks');
  const d = await resp.json();
  state.benchData = d;
  renderBenchmarkCharts(d);

  el('statTableBody').innerHTML = (d.statistical_results ?? []).map((r) => `
    <tr class="hover:bg-slate-800/50 border-b border-slate-800/60">
      <td class="px-4 py-2 font-sans font-medium text-slate-100">${escapeHtml(r.instance)}</td>
      <td class="px-4 py-2 text-end">${r.seeds}</td>
      <td class="px-4 py-2 text-end">${r.mean_obj}</td>
      <td class="px-4 py-2 text-end">${r.best_obj}</td>
      <td class="px-4 py-2 text-end">${r.std_obj}</td>
      <td class="px-4 py-2 text-end">${r.mean_runtime_s}</td>
    </tr>`).join('');

  el('compTableBody').innerHTML = (d.competitor_comparison ?? []).map((r) => `
    <tr class="hover:bg-slate-800/50 border-b border-slate-800/60">
      <td class="px-4 py-2 font-sans font-medium text-slate-100">${escapeHtml(r.instance)}</td>
      <td class="px-4 py-2 text-end">${r.neusolver_obj}</td>
      <td class="px-4 py-2 text-end">${r.ortools_obj}</td>
      <td class="px-4 py-2 text-end ${r.gap_vs_ortools_pct <= 0 ? 'text-emerald-400 font-semibold' : ''}">${r.gap_vs_ortools_pct > 0 ? '+' : ''}${r.gap_vs_ortools_pct}%</td>
      <td class="px-4 py-2 text-end font-sans">${r.neusolver_audit ? 'Pass' : 'Fail'}</td>
    </tr>`).join('');
}

// ======================== API EXPLORER ========================
export function renderApiExplorer() {
  const list = el('apiEndpointList');
  if (!list) return;
  const endpoints = getApiEndpoints();
  list.innerHTML = endpoints.map((ep, i) => `
    <button type="button" data-ep="${i}" class="w-full text-start rounded-lg px-3 py-2 cursor-pointer transition-colors ${i === state.activeApiIdx ? 'bg-sky-400 text-slate-950 font-semibold' : 'hover:bg-slate-800 text-slate-200'}">
      <div class="font-mono text-xs font-semibold truncate">${ep.method} ${ep.path}</div>
      <div class="text-[11px] ${i === state.activeApiIdx ? 'text-slate-900' : 'text-slate-400'} mt-0.5">${ep.desc}</div>
    </button>`).join('');
  list.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    state.activeApiIdx = +b.dataset.ep;
    renderApiExplorer();
  }));
  const ep = endpoints[state.activeApiIdx];
  el('apiCurrentEndpoint').textContent = `${ep.method} ${ep.path}`;
  const bodyWrap = el('apiBodyWrap');
  if (ep.method === 'POST') {
    bodyWrap.classList.remove('hidden');
    el('apiReqBody').value = JSON.stringify(ep.dynamicBody ? ep.dynamicBody() : ep.body, null, 2);
  } else {
    bodyWrap.classList.add('hidden');
  }
}

export function bindPanelControls() {
  el('exportCsvBtn')?.addEventListener('click', () => {
    if (!state.result?.routes?.[state.selectedVehicleId]) {
      toast('Run a solve first to export CSV manifest');
      return;
    }
    exportCsvManifest(state.selectedVehicleId, state.result.routes[state.selectedVehicleId]);
  });

  el('fleetSearchInput')?.addEventListener('input', (e) => {
    state.fleetSearch = e.target.value;
    renderFleetView();
  });
  el('missionSearchInput')?.addEventListener('input', (e) => {
    state.missionSearch = e.target.value;
    renderMissionList();
  });
  document.querySelectorAll('[data-fleet-kind]').forEach((b) => {
    b.addEventListener('click', () => {
      state.fleetFilterKind = b.dataset.fleetKind;
      document.querySelectorAll('[data-fleet-kind]').forEach((x) => x.classList.toggle('active', x === b));
      renderFleetView();
    });
  });

  el('milpSense')?.addEventListener('change', (e) => { state.milp.sense = e.target.value; });
  el('milpAddVarBtn')?.addEventListener('click', () => {
    if (state.milp.objective.length >= 20) { toast('Max 20 binary variables'); return; }
    state.milp.objective.push(1);
    state.milp.constraints.forEach((c) => c.coeffs.push(0));
    renderMilpEditor();
  });
  el('milpAddConBtn')?.addEventListener('click', () => {
    state.milp.constraints.push({ coeffs: state.milp.objective.map(() => 1), sense: '<=', rhs: 2 });
    renderMilpEditor();
  });
  el('milpSolveBtn')?.addEventListener('click', solveMilpUI);
  document.querySelectorAll('[data-milp-preset]').forEach((b) => {
    b.addEventListener('click', () => {
      state.milp = deepClone(MILP_PRESETS[b.dataset.milpPreset]);
      renderMilpEditor();
      solveMilpUI();
    });
  });

  el('priorWeightBtn')?.addEventListener('click', () => {
    state.priorMode = 'weight';
    el('priorWeightBtn').className = 'seg-btn active';
    el('priorEffBtn').className = 'seg-btn';
    renderBenchPriors();
  });
  el('priorEffBtn')?.addEventListener('click', () => {
    state.priorMode = 'efficiency';
    el('priorEffBtn').className = 'seg-btn active';
    el('priorWeightBtn').className = 'seg-btn';
    renderBenchPriors();
  });

  el('apiSendBtn')?.addEventListener('click', async () => {
    const endpoints = getApiEndpoints();
    const ep = endpoints[state.activeApiIdx];
    const t0 = performance.now();
    el('apiMeta').textContent = 'Sending...';
    try {
      const opts = { method: ep.method, headers: {} };
      if (ep.method === 'POST') {
        opts.headers['Content-Type'] = 'application/json';
        opts.body = el('apiReqBody').value;
      }
      const resp = await fetch(ep.path, opts);
      const ms = (performance.now() - t0).toFixed(1);
      const text = await resp.text();
      let pretty = text;
      try { pretty = JSON.stringify(JSON.parse(text), null, 2); } catch { /* noop */ }
      el('apiMeta').textContent = `HTTP ${resp.status} · ${ms} ms`;
      el('apiRespPre').textContent = pretty.slice(0, 14000);
    } catch (err) {
      el('apiMeta').textContent = 'Error';
      el('apiRespPre').textContent = err.message;
    }
  });
}
