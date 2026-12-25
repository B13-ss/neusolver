import { state, el } from './state.js';

const GRID_COLOR = 'rgba(148, 163, 184, 0.12)';
const TICK_COLOR = '#94A3B8';

export function renderConvergenceChart(rows = []) {
  const canvas = el('convergenceChart');
  if (!canvas || typeof window.Chart === 'undefined') return;
  if (state.charts.conv) state.charts.conv.destroy();
  state.charts.conv = new window.Chart(canvas.getContext('2d'), {
    type: 'line',
    data: {
      labels: rows.map((d) => d.iteration),
      datasets: [
        { label: 'Incumbent', data: rows.map((d) => d.incumbent), borderColor: '#38BDF8', backgroundColor: 'rgba(56,189,248,0.12)', fill: true, tension: 0.25, pointRadius: 1.5, borderWidth: 2 },
        { label: 'Dual Bound', data: rows.map((d) => d.dual_bound), borderColor: '#64748B', borderDash: [4, 4], tension: 0.2, pointRadius: 0, borderWidth: 1.5 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { position: 'bottom', labels: { color: TICK_COLOR, boxWidth: 10, font: { size: 10 } } } },
      scales: {
        x: { grid: { display: false }, ticks: { color: TICK_COLOR, font: { size: 9 } } },
        y: { grid: { color: GRID_COLOR }, ticks: { color: TICK_COLOR, font: { size: 9 } } },
      },
    },
  });
}

export function renderSocChart(route) {
  const canvas = el('socChart');
  if (!canvas || typeof window.Chart === 'undefined' || !route || !state.problem) return;
  if (state.charts.soc) state.charts.soc.destroy();
  const veh = state.problem.vehicles.find((v) => v.id === state.selectedVehicleId) ?? state.problem.vehicles[0];
  if (!veh) return;
  const isFuel = veh.mode === 'ice_truck' || veh.mode === 'cargo_plane';
  const labels = [];
  const vals = [];
  (route.events ?? []).forEach((ev) => {
    labels.push(ev.node_id);
    vals.push(ev.battery_arrival_kwh);
    if (['charge', 'refuel', 'airport_stop', 'battery_swap'].includes(ev.kind)) {
      labels.push(`${ev.node_id}+`);
      vals.push(ev.battery_departure_kwh);
    }
  });
  const usableFrac = isFuel ? 1.0 : (state.result?.metadata?.usable_battery_frac ?? 1.0);
  const effCap = (veh.battery_kwh ?? veh.fuel_liters ?? 100) * usableFrac;
  const datasets = [
    { label: isFuel ? 'Fuel (L)' : 'SoC (kWh)', data: vals, borderColor: isFuel ? '#F97316' : '#10B981', backgroundColor: isFuel ? 'rgba(249,115,22,0.14)' : 'rgba(16,185,129,0.14)', fill: true, tension: 0.15, pointRadius: 2 },
  ];
  if (!isFuel) {
    datasets.push({ label: '80% CC-CV', data: labels.map(() => effCap * 0.8), borderColor: '#F59E0B', borderDash: [4, 4], pointRadius: 0, borderWidth: 1.2 });
    if (usableFrac < 0.999) {
      datasets.push({ label: `Derated (${Math.round(usableFrac * 100)}%)`, data: labels.map(() => effCap), borderColor: '#F43F5E', borderDash: [3, 3], pointRadius: 0, borderWidth: 1.2 });
    }
  } else {
    datasets.push({ label: 'Reserve', data: labels.map(() => veh.reserve_kwh ?? veh.reserve_fuel_liters ?? 0), borderColor: '#F43F5E', borderDash: [3, 3], pointRadius: 0, borderWidth: 1.2 });
  }
  state.charts.soc = new window.Chart(canvas.getContext('2d'), {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'bottom', labels: { color: TICK_COLOR, boxWidth: 10, font: { size: 10 } } } },
      scales: {
        x: { grid: { display: false }, ticks: { color: TICK_COLOR, font: { size: 9 } } },
        y: { min: 0, max: (veh.battery_kwh ?? veh.fuel_liters ?? 100) * 1.05, grid: { color: GRID_COLOR }, ticks: { color: TICK_COLOR, font: { size: 9 } } },
      },
    },
  });
}

export function renderLiveBanditChart(ops = []) {
  const canvas = el('liveBanditChart');
  if (!canvas || typeof window.Chart === 'undefined') return;
  if (state.charts.liveBandit) state.charts.liveBandit.destroy();
  state.charts.liveBandit = new window.Chart(canvas.getContext('2d'), {
    type: 'bar',
    data: {
      labels: ops.map((o) => o.pair),
      datasets: [{ data: ops.map((o) => o.avg_reward), backgroundColor: '#A78BFA', borderRadius: 4 }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: GRID_COLOR }, ticks: { color: TICK_COLOR, font: { size: 9 } } },
        y: { grid: { display: false }, ticks: { color: '#CBD5E1', font: { family: 'JetBrains Mono', size: 9 } } },
      },
    },
  });
}

export function renderBenchPriors() {
  const canvas = el('benchPriorsChart');
  if (!canvas || !state.benchData || typeof window.Chart === 'undefined') return;
  if (state.charts.benchPriors) state.charts.benchPriors.destroy();
  const top = (state.benchData.bandit_priors ?? []).slice(0, 12);
  state.charts.benchPriors = new window.Chart(canvas.getContext('2d'), {
    type: 'bar',
    data: {
      labels: top.map((p) => p.pair),
      datasets: [{ data: top.map((p) => (state.priorMode === 'weight' ? p.weight : p.efficiency)), backgroundColor: state.priorMode === 'weight' ? '#38BDF8' : '#A78BFA', borderRadius: 4 }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: GRID_COLOR }, ticks: { color: TICK_COLOR } },
        y: { grid: { display: false }, ticks: { color: '#CBD5E1', font: { family: 'JetBrains Mono', size: 10 } } },
      },
    },
  });
}

export function renderBenchmarkCharts(d) {
  if (!d || typeof window.Chart === 'undefined') return;
  const abCanvas = el('benchAblationChart');
  const cppCanvas = el('benchCppChart');
  if (abCanvas) {
    if (state.charts.benchAblation) state.charts.benchAblation.destroy();
    state.charts.benchAblation = new window.Chart(abCanvas.getContext('2d'), {
      type: 'bar',
      data: {
        labels: d.ablation_results.map((r) => r.mode),
        datasets: [{ data: d.ablation_results.map((r) => r.mean_obj), backgroundColor: d.ablation_results.map((r) => (r.mode === 'Full_Hybrid' ? '#38BDF8' : '#334155')), borderRadius: 6 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { x: { grid: { display: false }, ticks: { color: TICK_COLOR } }, y: { grid: { color: GRID_COLOR }, ticks: { color: TICK_COLOR } } },
      },
    });
  }
  if (cppCanvas) {
    if (state.charts.benchCpp) state.charts.benchCpp.destroy();
    state.charts.benchCpp = new window.Chart(cppCanvas.getContext('2d'), {
      type: 'line',
      data: {
        labels: d.cpp_vs_python.map((r) => r.op.replace('dist_matrix_', '')),
        datasets: [{ label: 'Speedup (×)', data: d.cpp_vs_python.map((r) => r.speedup_x), borderColor: '#10B981', backgroundColor: 'rgba(16,185,129,0.14)', fill: true, tension: 0.25, pointRadius: 4 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { y: { min: 0, grid: { color: GRID_COLOR }, ticks: { color: TICK_COLOR, callback: (v) => `${v}×` } }, x: { grid: { display: false }, ticks: { color: TICK_COLOR } } },
      },
    });
  }
  renderBenchPriors();
}
