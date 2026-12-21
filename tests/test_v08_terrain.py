"""Tests for NeuSolver v0.8.0 Terrain & Hazard Overlay and v3 GNN integration."""
from __future__ import annotations

import zipfile
import numpy as np
from fastapi.testclient import TestClient

from neusolver import __version__
from neusolver.api.server import app
from neusolver.core.neural import DEFAULT_GNN_V2_WEIGHTS_PATH, DEFAULT_GNN_V3_WEIGHTS_PATH
from neusolver.verticals.evrp.evaluator import RouteEvaluator
from neusolver.verticals.evrp.io import load_problem
from neusolver.verticals.evrp.terrain import (
    REGION_PRESETS,
    TerrainHazardOverlay,
    apply_terrain_and_hazards,
    build_terrain_edge_features,
)


def test_elevation_regen_and_storm_physics():
    dist = np.array([[0.0, 20.0], [20.0, 0.0]])
    elev = np.array([500.0, 1300.0])  # 0->1 is 800m uphill; 1->0 is 800m downhill
    overlay = TerrainHazardOverlay(
        elev_m=elev,
        storm_zones=((0, 1, 0.8),),
        vehicle_mass_kg=12000.0,
    )
    tm = apply_terrain_and_hazards(dist, base_speed_kmph=60.0, base_kwh_per_km=1.0, overlay=overlay)
    assert tm.energy_kwh[0, 1] > tm.energy_kwh[1, 0], "Uphill + storm must consume more energy than downhill"
    assert tm.time_min[0, 1] > tm.time_min[1, 0], "Storm must slow travel time"
    assert tm.slope_pct[0, 1] > 0.0 and tm.slope_pct[1, 0] < 0.0


def test_barriers_and_station_outages_hard_mask():
    dist = np.full((4, 4), 10.0)
    np.fill_diagonal(dist, 0.0)
    overlay = TerrainHazardOverlay(blocked_edges=((0, 1),), offline_stations=(3,))
    tm = apply_terrain_and_hazards(dist, overlay=overlay)
    assert tm.blocked_mask[0, 1] and np.isinf(tm.time_min[0, 1]) and np.isinf(tm.energy_kwh[0, 1])
    assert not tm.blocked_mask[0, 2]
    assert np.all(tm.blocked_mask[:, 3]) and np.all(tm.blocked_mask[3, :])


def test_terrain_edge_features_10dim_finite():
    from pathlib import Path
    demo = Path(__file__).resolve().parents[1] / "examples" / "evrptw_demo.json"
    problem = load_problem(str(demo))
    evaluator = RouteEvaluator(problem)
    n = len(evaluator.all_nodes)
    elev = np.linspace(480.0, 1200.0, n)
    overlay = TerrainHazardOverlay(
        elev_m=elev,
        blocked_edges=((1, 2),),
        storm_zones=((0, 1, 0.6),),
    )
    feats, node_types, blocked = build_terrain_edge_features(problem, evaluator, overlay=overlay)
    assert feats.shape == (n, n, 10)
    assert node_types.shape == (n,)
    assert blocked[1, 2] and feats[1, 2, 9] == 1.0 and feats[1, 2, 3] == -1.0
    assert np.all(np.isfinite(feats)), "Edge features must stay finite even with blocked arcs"
    assert set(REGION_PRESETS.keys()) == {"germany_bavaria", "poland_corridor", "romania_carpathians"}


def test_v08_weights_and_api_health():
    assert __version__ == "0.8.0"
    assert DEFAULT_GNN_V2_WEIGHTS_PATH.is_file() and zipfile.is_zipfile(DEFAULT_GNN_V2_WEIGHTS_PATH)
    assert DEFAULT_GNN_V3_WEIGHTS_PATH.is_file() and zipfile.is_zipfile(DEFAULT_GNN_V3_WEIGHTS_PATH)

    c = TestClient(app)
    h = c.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["version"] == "0.8.0"
    assert body["gnn_v2_weights_available"] is True
    assert body["gnn_v3_weights_available"] is True
