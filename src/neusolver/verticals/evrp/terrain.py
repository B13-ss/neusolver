"""Terrain, Weather, Barrier & Station-Outage Overlay for NeuSolver v0.8.0.

Provides physics-first modeling of:
- Elevation gain/loss (uphill energy penalty + EV regenerative braking downhill)
- Dynamic storm zones (speed slowdown + energy consumption surge)
- Hard road closures / barriers (infinite cost, strict hard mask)
- Station outages (unavailable chargers/refueling hubs masked out)
- 10-dimensional normalized edge feature builder matching ``gnn_edge_scorer_v3_600.pt``
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

REGION_PRESETS: dict[str, dict[str, Any]] = {
    "germany_bavaria": {
        "road_factor": 1.24,
        "elev_range_m": (480.0, 1450.0),
        "base_speed_kmph": 68.0,
        "base_kwh_per_km": 0.85,
        "vehicle_mass_kg": 10000.0,
    },
    "poland_corridor": {
        "road_factor": 1.22,
        "elev_range_m": (80.0, 420.0),
        "base_speed_kmph": 80.0,
        "base_kwh_per_km": 1.15,
        "vehicle_mass_kg": 14000.0,
    },
    "romania_carpathians": {
        "road_factor": 1.30,
        "elev_range_m": (60.0, 1950.0),
        "base_speed_kmph": 62.0,
        "base_kwh_per_km": 1.20,
        "vehicle_mass_kg": 13500.0,
    },
}


@dataclass(frozen=True)
class TerrainHazardOverlay:
    """Optional real-world terrain & dynamic hazard overlay for an EVRPTW-NL problem."""

    elev_m: np.ndarray | None = None
    blocked_edges: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    storm_zones: tuple[tuple[int, int, float], ...] = field(default_factory=tuple)
    offline_stations: tuple[int, ...] = field(default_factory=tuple)
    vehicle_mass_kg: float = 12000.0
    eta_drive: float = 0.85
    eta_regen: float = 0.55

    def __post_init__(self) -> None:
        if not (0.0 < self.eta_drive <= 1.0):
            raise ValueError(f"eta_drive must be in (0, 1], got {self.eta_drive}")
        if not (0.0 <= self.eta_regen <= 1.0):
            raise ValueError(f"eta_regen must be in [0, 1], got {self.eta_regen}")
        if self.vehicle_mass_kg <= 0.0:
            raise ValueError(f"vehicle_mass_kg must be > 0, got {self.vehicle_mass_kg}")


@dataclass(frozen=True)
class TerrainMatrices:
    time_min: np.ndarray
    energy_kwh: np.ndarray
    storm_severity: np.ndarray
    slope_pct: np.ndarray
    blocked_mask: np.ndarray


def apply_terrain_and_hazards(
    dist_km: np.ndarray,
    base_speed_kmph: float = 70.0,
    base_kwh_per_km: float = 1.0,
    overlay: TerrainHazardOverlay | None = None,
) -> TerrainMatrices:
    """Apply elevation, regenerative braking, storms, barriers, and station outages."""
    dist = np.asarray(dist_km, dtype=np.float64)
    n = dist.shape[0]
    time_min = (dist / max(base_speed_kmph, 1e-6)) * 60.0
    energy_kwh = dist * base_kwh_per_km
    storm_sev = np.zeros((n, n), dtype=np.float32)
    slope_pct = np.zeros((n, n), dtype=np.float32)
    blocked = np.eye(n, dtype=bool)

    if overlay is not None:
        if overlay.elev_m is not None:
            elev = np.asarray(overlay.elev_m, dtype=np.float64)
            if elev.shape != (n,):
                raise ValueError(f"elev_m must have shape ({n},), got {elev.shape}")
            dh = elev[None, :] - elev[:, None]  # positive = uphill
            slope_pct = np.clip(dh / np.maximum(dist * 1000.0, 50.0), -0.25, 0.25).astype(np.float32)
            g = 9.81
            uphill_kwh = np.maximum(dh, 0.0) * overlay.vehicle_mass_kg * g / (3.6e6 * overlay.eta_drive)
            regen_kwh = np.maximum(-dh, 0.0) * overlay.vehicle_mass_kg * g * overlay.eta_regen / 3.6e6
            energy_kwh = np.maximum(energy_kwh + uphill_kwh - regen_kwh, 0.05 * dist)

        for i, j, sev in overlay.storm_zones:
            if 0 <= i < n and 0 <= j < n and i != j:
                s = float(np.clip(sev, 0.0, 1.0))
                storm_sev[i, j] = max(storm_sev[i, j], s)
                time_min[i, j] *= 1.0 + 0.9 * s
                energy_kwh[i, j] *= 1.0 + 0.45 * s

        for i, j in overlay.blocked_edges:
            if 0 <= i < n and 0 <= j < n:
                blocked[i, j] = True

        for s_idx in overlay.offline_stations:
            if 0 <= s_idx < n:
                blocked[:, s_idx] = True
                blocked[s_idx, :] = True

    time_min = np.where(blocked, np.inf, time_min)
    energy_kwh = np.where(blocked, np.inf, energy_kwh)
    return TerrainMatrices(
        time_min=time_min,
        energy_kwh=energy_kwh,
        storm_severity=storm_sev,
        slope_pct=slope_pct,
        blocked_mask=blocked,
    )


def build_terrain_edge_features(
    problem: Any,
    evaluator: Any,
    overlay: TerrainHazardOverlay | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 10-dim normalized edge features matching ``gnn_edge_scorer_v3_600.pt``.

    Feature order:
        [0] dist_norm, [1] time_norm, [2] energy_norm, [3] tw_slack_norm,
        [4] demand_j_norm, [5] is_station_j, [6] elev_gain_norm, [7] slope_pct,
        [8] storm_severity, [9] is_blocked

    Returns ``(edge_features, node_types, blocked_mask)``.
    """
    nodes = evaluator.all_nodes
    n = len(nodes)
    dist_km = np.asarray(evaluator.dist_matrix, dtype=np.float64)
    v0 = problem.vehicles[0]

    tm = apply_terrain_and_hazards(
        dist_km,
        base_speed_kmph=float(v0.speed_kmph),
        base_kwh_per_km=float(v0.consumption_kwh_per_km),
        overlay=overlay,
    )

    node_types = np.array(
        [0 if nd.kind == "depot" else (1 if nd.kind == "customer" else 2) for nd in nodes],
        dtype=np.int64,
    )
    demands = np.array([float(getattr(nd, "demand", 0.0)) for nd in nodes], dtype=np.float32)
    due = np.asarray(evaluator.due_arr, dtype=np.float64)
    due_finite = np.where(np.isfinite(due), due, 1440.0)

    max_d = max(float(np.max(dist_km)), 1e-6)
    finite_t = np.where(np.isfinite(tm.time_min), tm.time_min, max_d * 2.0)
    finite_e = np.where(np.isfinite(tm.energy_kwh), tm.energy_kwh, max_d * 2.0)

    if overlay is not None and overlay.elev_m is not None:
        elev = np.asarray(overlay.elev_m, dtype=np.float64)
        dh_norm = np.clip((elev[None, :] - elev[:, None]) / 1000.0, -2.0, 2.0)
    else:
        dh_norm = np.zeros((n, n), dtype=np.float64)

    tw_slack = np.clip((due_finite[None, :] - finite_t) / 1000.0, -1.0, 1.5)
    tw_slack = np.where(tm.blocked_mask, -1.0, tw_slack)
    demand_scale = max(float(np.max(demands)), 1.0)

    feats = np.stack(
        [
            dist_km / max_d,
            finite_t / max(float(np.max(finite_t)), 1e-6),
            finite_e / max(float(np.max(finite_e)), 1e-6),
            tw_slack,
            np.broadcast_to(demands[None, :] / demand_scale, (n, n)),
            np.broadcast_to((node_types == 2)[None, :].astype(np.float32), (n, n)),
            dh_norm,
            tm.slope_pct,
            tm.storm_severity,
            tm.blocked_mask.astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)

    return feats, node_types, tm.blocked_mask
