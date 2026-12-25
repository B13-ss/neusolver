"""Risk-aware neurosymbolic routing: ensemble uncertainty, Pareto label-setting,
Ornstein-Uhlenbeck storm scenarios with Kantorovich reduction. Pure NumPy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class NeuralEnsembleUncertainty:
    """MC-dropout-style ensemble over a NumPy GNNEdgeScorer."""

    def __init__(self, scorer: Any, n_members: int = 8,
                 dropout: float = 0.15, seed: int = 17):
        if n_members < 1:
            raise ValueError("n_members must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.scorer = scorer
        self.n = n_members
        self.p = dropout
        self.rng = np.random.default_rng(seed)

    def predict_with_uncertainty(
        self, problem: Any, evaluator: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        from neusolver.core.neural import build_spatial_temporal_graph, _sigmoid

        graph = build_spatial_temporal_graph(problem, evaluator)
        logits = self.scorer.forward_logits(graph)
        keep = 1.0 - self.p
        members = np.empty((self.n,) + logits.shape, dtype=np.float64)

        for k in range(self.n):
            mask = (self.rng.random(logits.shape) < keep).astype(np.float64) / keep
            members[k] = _sigmoid(logits * mask)

        mean = np.mean(members, axis=0)
        std = np.std(members, axis=0)
        np.fill_diagonal(mean, 0.0)
        np.fill_diagonal(std, 0.0)
        return np.clip(mean, 0.0, 1.0), np.clip(std, 0.0, 1.0)


@dataclass
class ParetoPath:
    nodes: list[int]
    time_min: float
    energy_kwh: float
    risk: float


class ParetoLabelSettingRouter:
    """Multi-objective (time, energy, risk) label-setting with dominance pruning."""

    def __init__(
        self,
        time_min: np.ndarray,
        energy_kwh: np.ndarray,
        risk: np.ndarray,
        blocked: np.ndarray,
        max_labels: int = 8,
    ):
        self.time = np.asarray(time_min, dtype=np.float64)
        self.energy = np.asarray(energy_kwh, dtype=np.float64)
        self.risk = np.asarray(risk, dtype=np.float64)
        self.blocked = np.asarray(blocked, dtype=bool)
        if not (self.time.shape == self.energy.shape == self.risk.shape == self.blocked.shape):
            raise ValueError("All edge matrices must have identical shapes")
        if self.time.ndim != 2 or self.time.shape[0] != self.time.shape[1]:
            raise ValueError("Edge matrices must be square")
        if max_labels < 1:
            raise ValueError("max_labels must be >= 1")
        self.max_labels = max_labels
        self.t_scale = max(np.nanmax(np.where(np.isfinite(self.time), self.time, 0)), 1e-6)
        self.e_scale = max(np.nanmax(np.where(np.isfinite(self.energy), self.energy, 0)), 1e-6)

    @staticmethod
    def _dominates(a: tuple, b: tuple) -> bool:
        return (
            all(x <= y + 1e-12 for x, y in zip(a, b))
            and any(x < y - 1e-12 for x, y in zip(a, b))
        )

    def _prune(self, labels: list[ParetoPath]) -> list[ParetoPath]:
        keep: list[ParetoPath] = []
        for lab in labels:
            values = (lab.time_min, lab.energy_kwh, lab.risk)
            if any(
                self._dominates((k.time_min, k.energy_kwh, k.risk), values)
                for k in keep
            ):
                continue
            keep = [
                k for k in keep
                if not self._dominates(
                    values, (k.time_min, k.energy_kwh, k.risk)
                )
            ]
            keep.append(lab)

        if len(keep) > self.max_labels:
            scores = [
                p.time_min / self.t_scale
                + p.energy_kwh / self.e_scale
                + p.risk
                for p in keep
            ]
            order = np.argsort(scores)
            keep = [keep[i] for i in order[:self.max_labels]]
        return keep

    def route(self, origin: int, dest: int) -> list[ParetoPath]:
        n = self.time.shape[0]
        if not (0 <= origin < n and 0 <= dest < n):
            raise IndexError("origin and dest must be valid node indices")
        labels: dict[int, list[ParetoPath]] = {
            origin: [ParetoPath([origin], 0.0, 0.0, 0.0)]
        }
        frontier = [origin]
        queued = {origin}

        while frontier:
            i = frontier.pop(0)
            queued.discard(i)
            for lab in list(labels.get(i, [])):
                for j in range(n):
                    if (
                        j == i or self.blocked[i, j] or j in lab.nodes
                        or not np.isfinite(self.time[i, j])
                        or not np.isfinite(self.energy[i, j])
                        or not np.isfinite(self.risk[i, j])
                    ):
                        continue

                    cand = ParetoPath(
                        lab.nodes + [j],
                        lab.time_min + float(self.time[i, j]),
                        lab.energy_kwh + float(self.energy[i, j]),
                        lab.risk + float(self.risk[i, j]),
                    )
                    old = labels.get(j, [])
                    merged = self._prune(old + [cand])
                    if merged != old:
                        labels[j] = merged
                        if j != dest and j not in queued:
                            frontier.append(j)
                            queued.add(j)

        return sorted(
            labels.get(dest, []),
            key=lambda p: p.time_min / self.t_scale
            + p.energy_kwh / self.e_scale + p.risk,
        )

    @staticmethod
    def cvar_edge_risk(risks: np.ndarray, alpha: float = 0.9) -> float:
        """Discrete CVaR_alpha of the per-edge risk distribution."""
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        r = np.sort(np.asarray(risks, dtype=np.float64).ravel())
        if r.size == 0:
            return 0.0
        k = max(1, int(np.ceil((1.0 - alpha) * len(r))))
        return float(np.mean(r[-k:]))


class StormScenarioGenerator:
    """Ornstein-Uhlenbeck storm evolution and greedy W1 scenario reduction."""

    def __init__(
        self, zones: int, theta: float = 0.15,
        sigma: float = 0.20, seed: int = 7
    ):
        if zones < 1:
            raise ValueError("zones must be >= 1")
        self.zones, self.theta, self.sigma = zones, theta, sigma
        self.rng = np.random.default_rng(seed)

    def simulate(
        self,
        severity0: np.ndarray,
        horizon_min: float = 360.0,
        dt_min: float = 15.0,
        n_scenarios: int = 64,
    ) -> np.ndarray:
        if dt_min <= 0 or horizon_min < 0 or n_scenarios < 1:
            raise ValueError("Invalid simulation horizon, step, or scenario count")
        initial = np.asarray(severity0, dtype=np.float64)
        if initial.shape != (self.zones,):
            raise ValueError(f"severity0 must have shape ({self.zones},)")
        steps = int(horizon_min / dt_min) + 1
        out = np.empty((n_scenarios, steps, self.zones), dtype=np.float64)
        out[:, 0, :] = initial
        h = dt_min / 60.0

        for s in range(n_scenarios):
            x = initial.copy()
            for t in range(1, steps):
                dw = self.rng.normal(0.0, np.sqrt(h), self.zones)
                x = x + self.theta * (0.5 - x) * h + self.sigma * dw
                out[s, t] = np.clip(x, 0.0, 1.0)
        return out

    @staticmethod
    def wasserstein_reduce(
        scenarios: np.ndarray, n_keep: int = 8
    ) -> tuple[np.ndarray, np.ndarray]:
        """Greedy W1 scenario reduction; returns retained scenarios and weights."""
        scenarios = np.asarray(scenarios, dtype=np.float64)
        if scenarios.ndim < 2 or scenarios.shape[0] < 1:
            raise ValueError("scenarios must contain at least one scenario")
        if not 1 <= n_keep <= scenarios.shape[0]:
            raise ValueError("n_keep must be between 1 and the scenario count")

        S = scenarios.reshape(scenarios.shape[0], -1)
        center = np.median(S, axis=0)
        kept = [int(np.argmin(np.abs(S - center).sum(axis=1)))]

        while len(kept) < n_keep:
            distances = np.min(
                np.stack([np.abs(S - S[k]).sum(axis=1) for k in kept]),
                axis=0,
            )
            distances[kept] = -1.0
            kept.append(int(np.argmax(distances)))

        dist = np.stack([np.abs(S - S[k]).sum(axis=1) for k in kept])
        assignment = np.argmin(dist, axis=0)
        weights = np.bincount(assignment, minlength=n_keep) / S.shape[0]
        return scenarios[kept], weights.astype(np.float64)
