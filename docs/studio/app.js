import {
  state,
  el,
  deepClone,
  toast,
  isGeoProblem,
  computeUsableBatteryPct,
} from './state.js';
import {
  formatSimClock,
  getMaxSimulationTime,
  findBestShowcaseTime,
} from './simulation.js';
import {
  configureMapCallbacks,
  bindMapControls,
  setViewMode,
  renderActiveMap,
  updateSimulationMarkers,
  refreshOpenVehicleInspector,
  fitAllNodes,
  closeMapInspector,
} from './map-view.js';
import {
  configureBuilderCallbacks,
  bindBuilderControls,
  renderBuilderViews,
} from './builder.js';
import { renderConvergenceChart } from './charts.js';
import {
  configurePanelCallbacks,
  bindPanelControls,
  renderHeaderSummary,
  renderMissionList,
  renderRunComparison,
  renderRiskParetoCard,
  renderVehicleDetails,
  renderRouteTimeline,
  updateTimelinePlayhead,
  renderFleetView,
  renderMilpEditor,
  loadBenchmarks,
  renderApiExplorer,
  updateResultUI,
} from './panels.js';

const VIEW_LABELS = {
  workbench: 'Control Tower',
  builder: 'Scenario Builder',
  fleet: 'Fleet Manager',
  cloud: 'Cloud Runs',
  milp: 'MILP Exact',
  benchmarks: 'Benchmarks',
  api: 'API Console',
};

const TOOL_HINTS = {
  inspect: 'Click any vehicle, stop, route, storm, or NFZ to inspect',
  customer: 'Click map to place a new customer stop',
  station: 'Click map to place a 120 kW EV charger',
  outage: 'Click any charging/fuel station to toggle outage',
  storm: 'Click map to place a storm slowdown zone',
  barrier: 'Click two points to place a blocked road barrier',
};

function switchView(view) {
  state.view = view;
  ['workbench', 'builder', 'fleet', 'cloud', 'milp', 'benchmarks', 'api'].forEach((v) => {
    el(`view-${v}`)?.classList.toggle('hidden', v !== view);
  });
  document.querySelectorAll('.rail-btn, .mob-tab').forEach((b) => {
    b.classList.toggle('active', b.dataset.view === view);
  });
  const bc = el('headerBreadcrumb');
  if (bc) bc.textContent = VIEW_LABELS[view] ?? view;
  if (view === 'workbench') {
    requestAnimationFrame(() => renderActiveMap(false));
  } else if (view === 'builder') {
    renderBuilderViews();
  } else if (view === 'fleet') {
    renderFleetView();
  } else if (view === 'benchmarks' && !state.benchData) {
    loadBenchmarks();
  } else if (view === 'api') {
    renderApiExplorer();
  }
}

function setLeftDrawerOpen(open) {
  state.leftOpen = open;
  el('configDrawer')?.classList.toggle('is-collapsed', !open);
  el('toggleLeftBtn')?.setAttribute('aria-expanded', String(open));
  setTimeout(() => renderActiveMap(false), 60);
}

function setLeftTab(tab) {
  state.leftTab = tab;
  ['missions', 'scenario', 'solver', 'layers'].forEach((t) => {
    el(`leftTab-${t}`)?.classList.toggle('hidden', t !== tab);
  });
  document.querySelectorAll('[data-left-tab]').forEach((b) => {
    b.classList.toggle('active', b.dataset.leftTab === tab);
  });
  if (tab === 'missions') renderMissionList();
}

function setOpsMode(mode) {
  state.opsMode = mode;
  const drawer = el('opsDrawer');
  if (!drawer) return;
  drawer.classList.remove('mode-collapsed', 'mode-normal', 'mode-tall');
  drawer.classList.add(`mode-${mode}`);
  const toggleBtn = el('opsToggleBtn');
  if (toggleBtn) toggleBtn.textContent = mode === 'collapsed' ? 'Expand' : 'Collapse';
  setTimeout(() => {
    renderActiveMap(false);
    if (mode !== 'collapsed' && state.opsTab === 'charts' && state.result) {
      renderConvergenceChart(state.result.metadata?.convergence ?? state.liveConvergence);
    }
  }, 50);
}

function setOpsTab(tab) {
  state.opsTab = tab;
  ['manifest', 'charts', 'risk'].forEach((t) => {
    el(`opsPane-${t}`)?.classList.toggle('hidden', t !== tab);
  });
  document.querySelectorAll('[data-ops-tab]').forEach((b) => {
    b.classList.toggle('active', b.dataset.opsTab === tab);
  });
  if (state.opsMode === 'collapsed') setOpsMode('normal');
  else if (tab === 'charts' && state.result) {
    renderConvergenceChart(state.result.metadata?.convergence ?? state.liveConvergence);
  }
}

// ======================== LIVE TIME-BASED SIMULATION LOOP ========================
function syncSimulationControls() {
  const scrubber = el('simScrubber');
  const clock = el('simClock');
  const playBtn = el('simPlayBtn');
  const maxT = Math.max(1, state.sim.maxTimeMin || 60);
  if (scrubber) {
    scrubber.max = String(Math.ceil(maxT));
    scrubber.value = String(Math.min(maxT, state.sim.timeMin));
  }
  if (clock) {
    clock.textContent = `${formatSimClock(state.sim.timeMin)} / ${formatSimClock(maxT)}`;
  }
  if (playBtn) {
    playBtn.textContent = state.sim.playing ? '⏸ Pause' : '▶ Play';
    playBtn.classList.toggle('bg-sky-400', state.sim.playing);
    playBtn.classList.toggle('text-slate-950', state.sim.playing);
  }
}

let _lastUiSync = 0;
function simFrame(nowMs) {
  if (!state.sim.playing) {
    state.sim.rafId = null;
    return;
  }
  const dtSec = Math.min(0.1, Math.max(0, (nowMs - (state.sim.lastFrameMs || nowMs)) / 1000));
  state.sim.lastFrameMs = nowMs;
  const maxT = Math.max(1, state.sim.maxTimeMin || 60);
  state.sim.timeMin += dtSec * Number(state.sim.speed || 30);
  if (state.sim.timeMin >= maxT) {
    state.sim.timeMin = maxT;
    state.sim.playing = false;
  }
  updateSimulationMarkers();
  refreshOpenVehicleInspector();
  updateTimelinePlayhead();
  syncSimulationControls();
  if (nowMs - _lastUiSync > 240 || !state.sim.playing) {
    _lastUiSync = nowMs;
    renderMissionList();
  }
  if (state.sim.playing) {
    state.sim.rafId = requestAnimationFrame(simFrame);
  } else {
    state.sim.rafId = null;
  }
}

function showDirtyBanner(show) {
  const b = el('dirtySolveBanner');
  if (!b) return;
  b.dataset.dirty = show ? 'true' : 'false';
}

function setDirtyState(dirty) {
  state.isDirty = Boolean(dirty);
  showDirtyBanner(state.isDirty);
  renderMissionList();
}

function scrubToTime(tMin) {
  const maxT = Math.max(1, state.sim.maxTimeMin || 60);
  state.sim.timeMin = Math.max(0, Math.min(maxT, Number(tMin) || 0));
  syncSimulationControls();
  updateSimulationMarkers();
  refreshOpenVehicleInspector();
  updateTimelinePlayhead();
  renderMissionList();
}

function setSimPlaying(play) {
  const maxT = Math.max(1, state.sim.maxTimeMin || 60);
  if (play && state.sim.timeMin >= maxT - 0.1) state.sim.timeMin = 0;
  state.sim.playing = Boolean(play);
  if (state.sim.playing) {
    state.sim.lastFrameMs = performance.now();
    if (!state.sim.rafId) state.sim.rafId = requestAnimationFrame(simFrame);
  } else if (state.sim.rafId) {
    cancelAnimationFrame(state.sim.rafId);
    state.sim.rafId = null;
  }
  syncSimulationControls();
  if (state.highlightVehicleId) renderActiveMap(false);
}

function resetSimulationForResult(res) {
  setSimPlaying(false);
  state.sim.maxTimeMin = getMaxSimulationTime(res);
  if (!res || !Object.keys(res.routes ?? {}).length) {
    state.sim.timeMin = 0;
  } else {
    state.sim.timeMin = Math.min(findBestShowcaseTime(state.problem, res), state.sim.maxTimeMin);
  }
  syncSimulationControls();
  updateSimulationMarkers();
  updateTimelinePlayhead();
  renderMissionList();
}

function updatePhysicsLabels() {
  const t = Number(el('tempRange').value);
  const w = Number(el('windRange').value);
  const r = Number(el('riskRange').value);
  const longOn = el('chkLongitudinal').checked;
  el('tempVal').textContent = `${t} °C`;
  el('windVal').textContent = `${w} km/h`;
  el('riskVal').textContent = r.toFixed(2);
  const pct = longOn ? Math.round(computeUsableBatteryPct(t) * 100) : 100;
  const battEl = el('usableBattBadge');
  if (battEl) {
    battEl.textContent = `Usable Battery: ${pct}%`;
    battEl.className = pct < 90
      ? 'text-[11px] font-mono text-amber-400 font-semibold tabular-nums'
      : 'text-[11px] font-mono text-slate-400 tabular-nums';
  }
}

function updateScenarioCounts() {
  const p = state.problem;
  if (!p) return;
  const hz = p.hazards ?? { zones: [], no_fly_zones: [], barriers: [], disabled_stations: [] };
  const modes = {};
  (p.vehicles ?? []).forEach((v) => { const m = v.mode ?? 'ev_truck'; modes[m] = (modes[m] ?? 0) + 1; });
  const modeStr = Object.entries(modes).map(([k, v]) => `${v} ${k.replace('_', ' ')}`).join(' · ');
  const elCnt = el('scenarioCounts');
  if (elCnt) {
    elCnt.textContent =
      `${p.customers.length} stops · ${p.stations.length} hubs (${(hz.disabled_stations ?? []).length} offline)\n` +
      `Fleet: ${modeStr}\n` +
      `${(hz.zones ?? []).length} storms · ${(hz.no_fly_zones ?? []).length} NFZs · ${(hz.barriers ?? []).length} closures`;
  }
  renderHeaderSummary();
  renderMissionList();
}

async function loadPresets() {
  try {
    const resp = await fetch('/v1/presets');
    const data = await resp.json();
    state.presets = data.presets ?? [];
    const sel = el('presetSelect');
    if (sel) {
      sel.innerHTML = state.presets.map((p) => `<option value="${p.id}">${p.name}</option>`).join('');
      sel.value = state.activePresetId;
    }
    applyPreset(state.activePresetId, true);
  } catch (err) {
    toast(`Failed to load presets: ${err.message}`);
  }
}

function applyProblemObject(problem, label = '', autoSolve = false) {
  state.problem = deepClone(problem);
  state.problem.hazards = state.problem.hazards ?? { zones: [], barriers: [], disabled_stations: [], no_fly_zones: [] };
  state.previousResult = state.result;
  state.result = null;
  state.guidance = null;
  state.selectedNodeId = state.problem.customers[0]?.id ?? state.problem.depot.id;
  state.selectedVehicleId = null;
  state.highlightVehicleId = null;
  state.followVehicleId = null;
  state.barrierStart = null;
  state.isDirty = false;
  showDirtyBanner(false);
  el('clearRouteHighlightBtn')?.classList.add('hidden');
  if (label && el('presetDesc')) el('presetDesc').textContent = label;
  updatePhysicsLabels();
  updateScenarioCounts();
  renderRunComparison(null, state.previousResult);
  renderRiskParetoCard();
  renderFleetView();
  renderBuilderViews();
  closeMapInspector();
  resetSimulationForResult(null);
  setViewMode(isGeoProblem() && typeof window.L !== 'undefined' ? 'map' : 'canvas', true);
  if (autoSolve) runSolve('sse');
}

function applyPreset(id, autoSolve = false) {
  const preset = state.presets.find((p) => p.id === id) ?? state.presets[0];
  if (!preset) return;
  state.activePresetId = preset.id;
  el('iterRange').value = String(preset.defaultIterations);
  el('iterVal').textContent = String(preset.defaultIterations);
  if (preset.problem.physics_params) {
    el('chkLongitudinal').checked = true;
    el('tempRange').value = String(preset.problem.physics_params.ambient_temp_c ?? 20);
    el('windRange').value = String(preset.problem.physics_params.wind_headwind_kmh ?? 0);
  } else {
    el('chkLongitudinal').checked = false;
    el('tempRange').value = '20';
    el('windRange').value = '0';
  }
  applyProblemObject(preset.problem, preset.description, autoSolve);
}

async function analyzeRiskAndPareto() {
  if (!state.problem) return;
  const btn = el('analyzeRiskBtn');
  if (btn) btn.textContent = 'Analyzing...';
  try {
    const resp = await fetch('/v1/neuro_guidance', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        problem: state.problem,
        ambient_temp_c: Number(el('tempRange').value),
        wind_headwind_kmh: Number(el('windRange').value),
        risk_aversion: Number(el('riskRange').value),
        n_ensemble: 12,
        n_scenarios: 48,
        n_keep_scenarios: 4,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      toast(`Risk analysis failed: ${data.detail ?? resp.statusText}`);
      return;
    }
    state.guidance = data;
    renderRiskParetoCard();
    setOpsTab('risk');
    toast(`Risk analyzed · CVaR90 ${data.cvar_90.toFixed(3)}`);
  } catch (err) {
    toast(`Risk error: ${err.message}`);
  } finally {
    if (btn) btn.textContent = 'Analyze Risk & Pareto';
  }
}

function setSolvingUI(active, label = 'Solving...') {
  const cancelBtn = el('cancelSolveBtn');
  const headerBtn = el('headerRunBtn');
  if (cancelBtn) cancelBtn.disabled = !active;
  if (headerBtn) {
    headerBtn.textContent = active ? 'Solving…' : (window.NeuI18n?.t?.('studio_run_btn') ?? 'Run Solve');
    headerBtn.disabled = active;
  }
  const hint = el('solveModeHint');
  if (hint) hint.textContent = label;
}

async function runSolve(mode = 'sse') {
  if (!state.problem) return;
  if (state.activeCancel) state.activeCancel();

  if (state.result && Number.isFinite(state.result.objective_km_equivalent)) {
    state.previousResult = state.result;
  }

  const maxRuntimeMs = Number(el('maxRuntimeRange')?.value ?? 8000);
  const seed = Number(el('seedInput')?.value ?? 2026);
  const payload = {
    problem: state.problem,
    iterations: Number(el('iterRange').value),
    max_runtime_ms: maxRuntimeMs,
    seed,
    neural_weight: Number(el('nwRange').value),
    bandit_mode: el('banditSelect').value,
    acceptance: el('acceptSelect').value,
    use_terrain: el('chkTerrain').checked,
    use_bandit_priors: el('chkPriors').checked,
    use_set_partitioning: el('chkSp').checked,
    use_longitudinal_physics: el('chkLongitudinal').checked,
    use_pareto_guidance: el('chkPareto').checked,
    routing_provider: el('chkOsrm')?.checked ? 'osrm' : 'haversine',
    ambient_temp_c: Number(el('tempRange').value),
    wind_headwind_kmh: Number(el('windRange').value),
    risk_aversion: Number(el('riskRange').value),
  };

  state.liveConvergence = [];
  state.selectedVehicleId = null;
  setSolvingUI(true, mode === 'ws' ? 'WS Streaming' : 'SSE Streaming');

  let gotTerminal = false;
  let lastMapPaint = 0;

  const handleProgress = (ev) => {
    state.liveConvergence.push(ev);
    const lbl = el('liveProgressLabel');
    if (lbl) lbl.textContent = `iter ${ev.iteration} · ${ev.elapsed_ms ?? 0}ms · impr ${ev.improvements_count ?? 0} · obj ${ev.incumbent}`;
    const gap = el('gapBadge');
    if (gap) gap.textContent = `Gap: ${ev.gap_pct}%`;
    const obj = el('kpiObj');
    if (obj) obj.textContent = Number(ev.incumbent).toFixed(2);
    const now = performance.now();
    if (ev.routes_snapshot && now - lastMapPaint > 260) {
      lastMapPaint = now;
      state.result = { ...(state.result ?? {}), routes: ev.routes_snapshot };
      renderActiveMap(false);
    }
    if (state.opsMode !== 'collapsed' && state.opsTab === 'charts') {
      renderConvergenceChart(state.liveConvergence);
    }
  };

  const handleResult = (res) => {
    gotTerminal = true;
    state.activeCancel = null;
    state.result = res;
    state.isDirty = false;
    showDirtyBanner(false);
    setSolvingUI(false, res.metadata?.time_limit_hit ? 'Time Limit' : 'Complete');
    const lbl = el('liveProgressLabel');
    if (lbl) lbl.textContent = `${res.status} · ${res.iterations} iters · ${res.metadata?.solve_ms ?? Math.round((res.runtime_seconds ?? 0) * 1000)}ms · ${res.metadata?.improvements_count ?? 0} impr`;
    updateResultUI(res);
    resetSimulationForResult(res);
    renderActiveMap(false);
  };

  const handleError = (msg) => {
    gotTerminal = true;
    state.activeCancel = null;
    setSolvingUI(false, 'Error');
    const lbl = el('liveProgressLabel');
    if (lbl) lbl.textContent = msg;
    toast(`Solve error: ${msg}`);
  };

  if (mode === 'ws') {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/v1/ws/solve_evrp`);
    state.activeCancel = () => {
      try { ws.send(JSON.stringify({ action: 'cancel' })); ws.close(); } catch { /* noop */ }
      state.activeCancel = null;
      setSolvingUI(false, 'Cancelled');
    };
    ws.onopen = () => ws.send(JSON.stringify(payload));
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === 'progress') handleProgress(msg.data);
      else if (msg.type === 'result') handleResult(msg.data);
      else if (msg.type === 'error') handleError(msg.data.message);
    };
    ws.onerror = () => handleError('WebSocket connection error');
    ws.onclose = () => {
      if (!gotTerminal && state.activeCancel) handleError('Stream closed before finishing');
    };
    return;
  }

  const ac = new AbortController();
  state.activeCancel = () => {
    ac.abort();
    state.activeCancel = null;
    setSolvingUI(false, 'Cancelled');
  };
  try {
    const resp = await fetch('/v1/solve_evrp/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: ac.signal,
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      handleError(err.detail ?? 'Request failed');
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const blocks = buf.split('\n\n');
      buf = blocks.pop() ?? '';
      for (const block of blocks) {
        const evMatch = block.match(/^event:\s*(.+)$/m);
        const dataMatch = block.match(/^data:\s*(.+)$/m);
        if (!evMatch || !dataMatch) continue;
        const type = evMatch[1].trim();
        const parsed = JSON.parse(dataMatch[1]);
        if (type === 'progress') handleProgress(parsed);
        else if (type === 'result') handleResult(parsed);
        else if (type === 'error') handleError(parsed.message);
      }
    }
    if (!gotTerminal) {
      handleError('Stream ended before receiving final solution');
    }
  } catch (err) {
    if (err.name !== 'AbortError') handleError(err.message);
  }
}

function init() {
  configureMapCallbacks({
    onScenarioChange: (msg) => {
      updateScenarioCounts();
      renderFleetView();
      renderBuilderViews();
      renderActiveMap(false);
      if (msg) toast(msg);
      runSolve('sse');
    },
    onNodeSelected: () => renderRiskParetoCard(),
    onRouteSelected: () => {
      renderMissionList();
      if (state.result) {
        renderVehicleDetails(state.result);
        renderRouteTimeline(state.result);
      }
    },
  });
  configurePanelCallbacks({
    switchView,
    onFleetMutated: (msg) => {
      updateScenarioCounts();
      setDirtyState(true);
      renderActiveMap(false);
      if (msg) toast(msg);
    },
    onScrubTime: (tMin) => scrubToTime(tMin),
  });
  configureBuilderCallbacks({
    onProblemReplaced: (problem, label, autoSolve) => {
      switchView('workbench');
      applyProblemObject(problem, label, autoSolve);
    },
    onProblemMutated: (msg) => {
      updateScenarioCounts();
      setDirtyState(true);
      renderFleetView();
      renderActiveMap(false);
      if (msg) toast(msg);
    },
    onSolveNow: () => {
      switchView('workbench');
      runSolve('sse');
    },
  });

  // Icon Rail & Mobile Bottom Nav
  document.querySelectorAll('.rail-btn, .mob-tab').forEach((b) => {
    b.addEventListener('click', () => switchView(b.dataset.view));
  });

  // Drawers & Tabs
  el('toggleLeftBtn')?.addEventListener('click', () => setLeftDrawerOpen(!state.leftOpen));
  el('closeLeftBtn')?.addEventListener('click', () => setLeftDrawerOpen(false));
  document.querySelectorAll('[data-left-tab]').forEach((b) => b.addEventListener('click', () => setLeftTab(b.dataset.leftTab)));
  document.querySelectorAll('[data-ops-tab]').forEach((b) => b.addEventListener('click', () => setOpsTab(b.dataset.opsTab)));
  el('opsToggleBtn')?.addEventListener('click', () => setOpsMode(state.opsMode === 'collapsed' ? 'normal' : 'collapsed'));
  el('opsMaxBtn')?.addEventListener('click', () => setOpsMode(state.opsMode === 'tall' ? 'normal' : 'tall'));

  // Simulation Dock controls
  el('simPlayBtn')?.addEventListener('click', () => setSimPlaying(!state.sim.playing));
  el('simResetBtn')?.addEventListener('click', () => {
    setSimPlaying(false);
    scrubToTime(0);
  });
  el('simSpeedSelect')?.addEventListener('change', (e) => {
    state.sim.speed = Number(e.target.value || 30);
  });
  el('simScrubber')?.addEventListener('input', (e) => {
    scrubToTime(e.target.value || 0);
  });

  // Controls
  el('headerRunBtn')?.addEventListener('click', () => { switchView('workbench'); runSolve('sse'); });
  el('streamSseBtn')?.addEventListener('click', () => { switchView('workbench'); runSolve('sse'); });
  el('streamWsBtn')?.addEventListener('click', () => { switchView('workbench'); runSolve('ws'); });
  el('cancelSolveBtn')?.addEventListener('click', () => {
    if (state.activeCancel) { state.activeCancel(); toast('Cancelled solve'); }
  });
  el('presetSelect')?.addEventListener('change', (e) => applyPreset(e.target.value, true));
  el('resetScenarioBtn')?.addEventListener('click', () => { applyPreset(state.activePresetId, true); toast('Scenario reset'); });
  el('clearHazardsBtn')?.addEventListener('click', () => {
    state.problem.hazards = { zones: [], no_fly_zones: [], barriers: [], disabled_stations: [] };
    state.barrierStart = null;
    updateScenarioCounts();
    setDirtyState(true);
    renderActiveMap(false);
    toast('Hazards cleared');
  });
  el('seedInput')?.addEventListener('input', (e) => {
    state.builder.seed = Number(e.target.value || 2026);
    if (el('bldSeed')) el('bldSeed').value = e.target.value;
  });
  document.querySelectorAll('[data-mission-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.missionFilter = btn.dataset.missionFilter;
      document.querySelectorAll('[data-mission-filter]').forEach((x) => x.classList.toggle('active', x === btn));
      renderMissionList();
    });
  });
  el('iterRange')?.addEventListener('input', (e) => { el('iterVal').textContent = e.target.value; });
  el('maxRuntimeRange')?.addEventListener('input', (e) => { el('maxRuntimeVal').textContent = `${e.target.value} ms`; });
  el('nwRange')?.addEventListener('input', (e) => { el('nwVal').textContent = Number(e.target.value).toFixed(2); });
  ['tempRange', 'windRange', 'riskRange', 'chkLongitudinal'].forEach((id) => {
    el(id)?.addEventListener('input', updatePhysicsLabels);
    el(id)?.addEventListener('change', updatePhysicsLabels);
  });
  el('chkHeatmap')?.addEventListener('change', (e) => {
    state.layers.heatmap = e.target.checked;
    document.querySelector('#interactiveLegend [data-layer="heatmap"]')?.classList.toggle('off', !state.layers.heatmap);
    renderActiveMap(false);
  });
  el('chkContours')?.addEventListener('change', (e) => {
    state.layers.contours = e.target.checked;
    el('leafletMap')?.classList.toggle('leaflet-show-contours', e.target.checked);
    renderActiveMap(false);
  });
  el('analyzeRiskBtn')?.addEventListener('click', analyzeRiskAndPareto);

  // Import / Export JSON
  el('importJsonInput')?.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const raw = JSON.parse(await file.text());
      applyProblemObject(raw.problem ?? raw, `Imported: ${file.name}`, true);
    } catch (err) {
      toast(`Import failed: ${err.message}`);
    }
    e.target.value = '';
  });
  el('exportJsonBtn')?.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify({ problem: state.problem, result: state.result }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `neusolver-${state.activePresetId}-result.json`;
    a.click();
    URL.revokeObjectURL(url);
    toast('Exported result JSON');
  });

  // Map editing toolbar
  document.querySelectorAll('.tool-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.tool = btn.dataset.tool;
      state.barrierStart = null;
      document.querySelectorAll('.tool-btn').forEach((b) => b.classList.toggle('active', b === btn));
      const hint = el('toolHint');
      if (hint) hint.textContent = TOOL_HINTS[state.tool] ?? '';
    });
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      switchView('workbench');
      runSolve('sse');
    } else if (e.key === 'Escape') {
      closeMapInspector();
    } else if (e.key === ' ' && !['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(document.activeElement?.tagName)) {
      if (state.view === 'workbench') { e.preventDefault(); setSimPlaying(!state.sim.playing); }
    } else if (e.key.toLowerCase() === 'f' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
      if (state.view === 'workbench') fitAllNodes();
    } else if (e.key.toLowerCase() === 'b' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
      if (state.view === 'workbench') setLeftDrawerOpen(!state.leftOpen);
    } else if (e.key === '[' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
      if (state.view === 'workbench') scrubToTime(state.sim.timeMin - state.sim.maxTimeMin * 0.05);
    } else if (e.key === ']' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
      if (state.view === 'workbench') scrubToTime(state.sim.timeMin + state.sim.maxTimeMin * 0.05);
    }
  });

  // Bridge for Firebase Cloud Runs module
  window.NeuStudioState = {
    getResult: () => state.result,
    getPresetId: () => state.activePresetId,
    getPresetName: () => state.presets.find((p) => p.id === state.activePresetId)?.name || state.activePresetId,
    refreshMap: () => renderActiveMap(true),
    switchView,
  };

  bindMapControls();
  bindPanelControls();
  bindBuilderControls();
  renderMilpEditor();
  state.leftOpen = window.innerWidth >= 1024;
  setLeftDrawerOpen(state.leftOpen);
  setLeftTab('missions');
  setOpsTab('manifest');
  setOpsMode('collapsed');

  let _lastWide = window.innerWidth >= 1024;
  window.addEventListener('resize', () => {
    const isWide = window.innerWidth >= 1024;
    if (_lastWide && !isWide && state.leftOpen) {
      setLeftDrawerOpen(false);
    }
    _lastWide = isWide;
    renderActiveMap(false);
  });
  loadPresets();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
