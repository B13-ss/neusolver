"""Neuro-symbolic terrain guidance for risk-adjusted EVRPTW routing."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from neusolver.verticals.evrp.terrain_physics import (
    VehiclePhysicsParams,
    PhysicsMatrices,
    compute_physics_edge_matrices,
)
from neusolver.verticals.evrp.risk_pareto import (
    NeuralEnsembleUncertainty,
    ParetoLabelSettingRouter,
    StormScenarioGenerator,
)


@dataclass(frozen=True)
class GuidanceResult:
    edge_prior: np.ndarray
    risk_matrix: np.ndarray
    epistemic_std: np.ndarray
    physics: PhysicsMatrices
    pareto_advice: dict[int, list]
    scenario_weights: np.ndarray = field(
        default_factory=lambda: np.array([1.0])
    )


class NeuroSymbolicTerrainGuidance:
    def __init__(
        self,
        scorer: Any,
        params: VehiclePhysicsParams | None = None,
        risk_aversion: float = 0.6,
        max_labels: int = 8,
        seed: int = 17,
    ):
        self.params = params or VehiclePhysicsParams()
        self.risk_aversion = float(np.clip(risk_aversion, 0.0, 1.0))
        self.max_labels = max_labels
        self.ensemble = NeuralEnsembleUncertainty(scorer, seed=seed)

    def build(
        self,
        problem: Any,
        evaluator: Any,
        dist_km: np.ndarray,
        elev_m: np.ndarray | None = None,
        curvature_km_inv: np.ndarray | None = None,
        ambient_temp_c: float = 20.0,
        wind_headwind_kmh: float = 0.0,
        storm_zones: tuple = (),
        blocked_edges: tuple = (),
        offline_stations: tuple = (),
        base_speed_kmph: float = 70.0,
    ) -> GuidanceResult:
        dist_km = np.asarray(dist_km, dtype=np.float64)
        phys = compute_physics_edge_matrices(
            dist_km,
            base_speed_kmph,
            elev_m,
            curvature_km_inv,
            ambient_temp_c,
            wind_headwind_kmh,
            storm_zones,
            blocked_edges,
            offline_stations,
            self.params,
        )
        n = dist_km.shape[0]
        p_mean, p_std = self.ensemble.predict_with_uncertainty(
            problem, evaluator
        )
        if p_mean.shape != (n, n) or p_std.shape != (n, n):
            raise ValueError("Neural scorer output must match dist_km shape")

        slope_risk = np.clip(np.abs(phys.slope_pct) / 0.25, 0.0, 1.0)
        epi = p_std / (float(p_std.max()) + 1e-9)
        risk = np.clip(
            0.45 * phys.storm_severity
            + 0.30 * slope_risk
            + 0.25 * epi,
            0.0,
            1.0,
        )
        risk = np.where(phys.blocked_mask, 1.0, risk)

        if storm_zones:
            initial_severity = np.array(
                [float(np.mean([item[2] for item in storm_zones]))],
                dtype=np.float64,
            )
            generator = StormScenarioGenerator(zones=1)
            scenarios = generator.simulate(initial_severity)
            _, weights = generator.wasserstein_reduce(scenarios, n_keep=4)
        else:
            weights = np.ones(1, dtype=np.float64)

        router = ParetoLabelSettingRouter(
            phys.time_min,
            phys.energy_kwh,
            risk,
            phys.blocked_mask,
            self.max_labels,
        )
        advice: dict[int, list] = {}
        for j in range(1, n):
            if evaluator.all_nodes[j].kind == "customer":
                advice[j] = router.route(0, j)

        prior = p_mean * np.exp(-self.risk_aversion * risk)
        prior = np.where(phys.blocked_mask, 0.0, prior)
        row_sums = prior.sum(axis=1, keepdims=True)
        prior = np.divide(
            prior,
            row_sums,
            out=np.zeros_like(prior),
            where=row_sums > 1e-9,
        )
        return GuidanceResult(prior, risk, p_std, phys, advice, weights)
