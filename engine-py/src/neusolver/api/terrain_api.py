"""FastAPI endpoints for NeuSolver terrain physics."""
from __future__ import annotations

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from neusolver.verticals.evrp.terrain_physics import (
    compute_physics_edge_matrices,
)

router = APIRouter()


class TerrainPhysicsRequest(BaseModel):
    dist_km: list[list[float]]
    elev_m: list[float] | None = None
    curvature_km_inv: list[list[float]] | None = None
    ambient_temp_c: float = 20.0
    wind_headwind_kmh: float = 0.0
    base_speed_kmph: float = 70.0
    storm_zones: list[tuple[int, int, float]] = Field(default_factory=list)
    blocked_edges: list[tuple[int, int]] = Field(default_factory=list)


@router.post("/v1/terrain_physics")
def terrain_physics(req: TerrainPhysicsRequest):
    matrices = compute_physics_edge_matrices(
        np.asarray(req.dist_km, dtype=np.float64),
        req.base_speed_kmph,
        None if req.elev_m is None else np.asarray(req.elev_m, dtype=np.float64),
        None if req.curvature_km_inv is None
        else np.asarray(req.curvature_km_inv, dtype=np.float64),
        req.ambient_temp_c,
        req.wind_headwind_kmh,
        req.storm_zones,
        req.blocked_edges,
    )

    return {
        "time_min": matrices.time_min.tolist(),
        "energy_kwh": matrices.energy_kwh.tolist(),
        "effective_speed_kmph": np.nan_to_num(
            matrices.effective_speed_kmph
        ).tolist(),
        "slope_pct": matrices.slope_pct.tolist(),
        "usable_battery_frac": matrices.usable_battery_frac,
        "regen_fraction": matrices.regen_fraction.tolist(),
        "fifo_ok": None,
    }
