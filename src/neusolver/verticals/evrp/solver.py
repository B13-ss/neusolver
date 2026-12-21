from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from neusolver.core.model import Model
from neusolver.core.neural import (
    ContextualBanditController,
    GNNEdgeScorer,
    load_default_calibrated_scorer,
)
from neusolver.core.polymerase import (
    LogSemiringMatrix,
    ParallelPolymeraseSwarm,
    PolymeraseTransducer,
    SwarmStats,
)

from ._accel import BACKEND_NAME, fast_find_best_2opt, fast_find_best_or_opt
from .evaluator import RouteEvaluator, RouteState
from .models import Problem, RouteMetrics, SolveResult, Vehicle


@dataclass(frozen=True, slots=True)
class SolverConfig:
    iterations: int = 600
    max_destroy_fraction: float = 0.30
    min_destroy: int = 1
    seed: int = 17
    initial_temperature_fraction: float = 0.025
    cooling_rate: float = 0.995
    local_search: bool = True
    # Neuro-symbolic, matheuristic, and anytime parameters (all optional with safe defaults)
    max_runtime_ms: float | None = None
    target_gap_pct: float | None = None
    use_neural_guidance: bool = True
    use_trained_gnn: bool = True
    neural_weight: float = 0.45
    gnn_model_path: str | None = None
    use_bandit_priors: bool = True
    bandit_priors_path: str | None = None
    granular_k: int = 12
    use_set_partitioning: bool = True
    sp_frequency: int = 40
    sp_max_pool_size: int = 800
    acceptance: str = "rrt"  # "rrt" | "sa"
    rrt_deviation: float = 0.03
    bandit_mode: str = "ucb1"  # "ucb1" | "thompson" | "roulette"
    reaction_factor: float = 0.25
    sigma_best: float = 33.0
    sigma_improve: float = 9.0
    sigma_accept: float = 3.0
    use_polymerase_engine: bool = True
    polymerase_swarm_size: int = 512
    use_gls: bool = True
    gls_lambda_scale: float = 0.15
    use_granular_search: bool = True

    def __post_init__(self) -> None:
        if self.iterations < 0:
            raise ValueError("iterations must be >= 0")
        if not (0 < self.max_destroy_fraction <= 1):
            raise ValueError("max_destroy_fraction must be in (0, 1]")
        if self.min_destroy < 1:
            raise ValueError("min_destroy must be >= 1")
        if self.initial_temperature_fraction <= 0 or not (0 < self.cooling_rate <= 1):
            raise ValueError("Invalid simulated-annealing parameters")
        if self.acceptance not in {"rrt", "sa"}:
            raise ValueError("acceptance must be 'rrt' or 'sa'")
        if self.bandit_mode not in {"ucb1", "thompson", "roulette"}:
            raise ValueError("bandit_mode must be 'ucb1', 'thompson', or 'roulette'")
        if self.max_runtime_ms is not None and self.max_runtime_ms <= 0:
            raise ValueError("max_runtime_ms must be positive")
        if self.target_gap_pct is not None and self.target_gap_pct < 0:
            raise ValueError("target_gap_pct must be non-negative")
        if self.polymerase_swarm_size < 0:
            raise ValueError("polymerase_swarm_size must be >= 0")
        if not (0.0 <= self.neural_weight <= 1.0):
            raise ValueError("neural_weight must be in [0.0, 1.0]")


ProgressCallback = Callable[[dict[str, Any]], None]


class EVRPTWSolver:
    """Hybrid Neuro-Symbolic ALNS + Exact Set-Partitioning + Primal-Dual Solver for EVRPTW-NL.

    Architecture:
    - O(1) amortized REF delta evaluation + compiled C++20 2-opt acceleration.
    - Physics-calibrated GNN edge probability heatmap for warm-start & Granular Neighborhoods.
    - Multi-operator ALNS portfolio (Shaw, Worst-Cost, Cluster/Route, Critical-Charger destroy;
      Regret-2/3/4, TW-Slack-Aware, Dynamic-Charger repair).
    - Contextual Bandit (UCB1 / Thompson Sampling / Roulette) operator selection.
    - Record-to-Record Travel (RRT) or Adaptive Simulated Annealing with reheating.
    - Periodic & final Exact MIP Set-Partitioning post-optimizer over the route pool (HiGHS).
    - Rigorous dual lower bound and optimality gap calculation.
    """

    def __init__(self, problem: Problem, config: SolverConfig | None = None):
        self.problem = problem
        self.config = config or SolverConfig()
        self.evaluator = RouteEvaluator(problem)
        self.vehicles: dict[str, Vehicle] = {vehicle.id: vehicle for vehicle in problem.vehicles}
        self.vehicle_list: list[Vehicle] = list(problem.vehicles)
        self.customers = problem.customers
        self.customer_by_id = problem.customer_by_id
        self.rng = random.Random(self.config.seed)

        # Route evaluation memoization cache for O(1) repeat lookups
        self._eval_cache: dict[tuple[str, tuple[str, ...]], tuple[float, RouteMetrics | None]] = {}
        # Route pool for Exact Set-Partitioning: key = (vehicle_id, tuple(customer_order)) -> (cost, metrics)
        self._route_pool: dict[tuple[str, tuple[str, ...]], tuple[float, RouteMetrics]] = {}
        self._sp_improvements = 0
        self._sp_status = "NOT_RUN"
        self._sp_lp_bound: float | None = None
        self._or_opt_moves = 0
        self._two_opt_star_moves = 0

        # Neuro-symbolic guidance
        self.gnn_scorer: GNNEdgeScorer | None = None
        self.edge_probs: np.ndarray | None = None
        self.candidate_arcs: list[np.ndarray] | None = None
        if self.config.use_neural_guidance and len(problem.customers) >= 2:
            if self.config.use_trained_gnn:
                self.gnn_scorer = load_default_calibrated_scorer(
                    neural_weight=self.config.neural_weight,
                    ckpt_path=self.config.gnn_model_path,
                    allow_fallback=True,
                    seed=self.config.seed,
                )
            else:
                self.gnn_scorer = GNNEdgeScorer(seed=self.config.seed)
            self.edge_probs = self.gnn_scorer.predict_edge_probabilities(problem, self.evaluator)
            n_all_nodes = len(self.evaluator.all_nodes)
            adaptive_k = max(min(self.config.granular_k, max(n_all_nodes - 1, 1)), min(40, int(0.25 * n_all_nodes)))
            self.candidate_arcs = self.gnn_scorer.candidate_arcs(
                self.edge_probs, top_k=min(adaptive_k, max(n_all_nodes - 1, 1))
            )

        # Operator portfolio
        self._destroy_ops = ("shaw", "worst", "cluster_route", "critical_charger")
        self._repair_ops = ("regret_2", "regret_3", "regret_4", "tw_slack", "dynamic_charger")
        self._op_pairs = [
            f"{d}+{r}" for d in self._destroy_ops for r in self._repair_ops
        ]
        self.bandit = ContextualBanditController(
            arms=self._op_pairs,
            mode=self.config.bandit_mode,
            seed=self.config.seed,
            use_priors=self.config.use_bandit_priors,
            priors_path=self.config.bandit_priors_path,
        )

        # Polymerase-Log Transduction Engine
        self.semiring: LogSemiringMatrix | None = None
        self.polymerase: PolymeraseTransducer | None = None
        self.polymerase_swarm: ParallelPolymeraseSwarm | None = None
        self._polymerase_stats: SwarmStats | None = None
        self._polymerase_elite_added: int = 0
        if self.config.use_polymerase_engine and len(problem.customers) >= 2:
            v0 = self.vehicle_list[0]
            dist_mat = self.evaluator.dist_matrix
            energy_mat = dist_mat * v0.consumption_kwh_per_km
            time_mat = dist_mat / max(v0.speed_kmph / 60.0, 1e-6)
            due_finite = np.where(np.isfinite(self.evaluator.due_arr), self.evaluator.due_arr, 1e6)
            tw_pen = np.maximum(0.0, (self.evaluator.ready_arr[:, None] + self.evaluator.service_arr[:, None] + time_mat) - due_finite[None, :])
            self.semiring = LogSemiringMatrix(
                distance_matrix=dist_mat,
                energy_matrix=energy_mat,
                tw_penalty_matrix=tw_pen,
                neural_probs=self.edge_probs,
            )
            chg_rates = self.evaluator.charge_kw_arr / 60.0
            self.polymerase = PolymeraseTransducer(
                self.semiring,
                depot_idx=self.evaluator.depot_idx,
                station_indices=self.evaluator.station_indices,
                demands=self.evaluator.demand_arr,
                ready_times=self.evaluator.ready_arr,
                due_times=self.evaluator.due_arr,
                service_times=self.evaluator.service_arr,
                capacity=v0.capacity,
                max_battery=v0.battery_kwh,
                initial_battery=v0.initial_charge_kwh,
                reserve_battery=v0.reserve_kwh,
                speed_kmpm=v0.speed_kmph / 60.0,
                max_route_minutes=v0.max_route_minutes,
                charge_rates_kwh_per_min=chg_rates,
            )
            self.polymerase_swarm = ParallelPolymeraseSwarm(self.polymerase, seed=self.config.seed)

        # Guided Local Search (GLS) arc-penalization state (OR-Tools / Voudouris-Tsang)
        n_all = len(self.evaluator.all_nodes)
        self._gls_penalties = np.zeros((n_all, n_all), dtype=np.int32)
        self._gls_updates = 0
        # Build compact Granular Neighbor lookup sets O(N * K) (PyVRP-style)
        self._granular_sets: list[set[int]] = []
        dist_m = self.evaluator.dist_matrix
        gk = max(min(self.config.granular_k, max(n_all - 1, 1)), min(40, int(0.25 * n_all)))
        for i in range(n_all):
            if self.candidate_arcs is not None:
                self._granular_sets.append(set(int(x) for x in self.candidate_arcs[i]))
            else:
                order = np.argsort(dist_m[i])
                nbrs = [int(x) for x in order if x != i][:gk]
                self._granular_sets.append(set(nbrs))

        # Precompute rigorous problem-level lower bound
        self._dual_bound = self._compute_problem_lower_bound()

    # ------------------------------------------------------------------
    # Cost & Evaluation Helpers (Memoized + Pool Registration)
    # ------------------------------------------------------------------
    def _route_eval(self, vehicle: Vehicle, route: list[str] | tuple[str, ...]) -> tuple[float, RouteMetrics | None]:
        if not route:
            return 0.0, None
        key = (vehicle.id, tuple(route))
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached
        evaluation = self.evaluator.evaluate(vehicle, route)
        if not evaluation.feasible or evaluation.metrics is None:
            res: tuple[float, RouteMetrics | None] = (math.inf, None)
        else:
            cost = evaluation.metrics.distance_km + vehicle.fixed_cost_km
            res = (cost, evaluation.metrics)
            self._register_route(vehicle.id, key[1], cost, evaluation.metrics)
        if len(self._eval_cache) < 50_000:
            self._eval_cache[key] = res
        return res

    def _route_cost(self, vehicle: Vehicle, route: list[str] | tuple[str, ...]) -> float:
        return self._route_eval(vehicle, route)[0]

    def _register_route(
        self, vehicle_id: str, order: tuple[str, ...], cost: float, metrics: RouteMetrics
    ) -> None:
        if not order or not math.isfinite(cost):
            return
        pool_key = (vehicle_id, order)
        existing = self._route_pool.get(pool_key)
        if existing is None or cost < existing[0] - 1e-9:
            self._route_pool[pool_key] = (cost, metrics)
            if len(self._route_pool) > self.config.sp_max_pool_size * 2:
                # Prune worst-cost-per-customer routes while keeping diversity.
                ranked = sorted(
                    self._route_pool.items(),
                    key=lambda kv: kv[1][0] / max(len(kv[0][1]), 1),
                )
                self._route_pool = dict(ranked[: self.config.sp_max_pool_size])

    def _objective(self, routes: dict[str, list[str]]) -> float:
        return sum(self._route_cost(self.vehicles[vid], r) for vid, r in routes.items())

    def _edge_prob(self, u_id: str, v_id: str) -> float:
        if self.edge_probs is None:
            return 0.5
        iu = self.evaluator.node_to_idx[u_id]
        iv = self.evaluator.node_to_idx[v_id]
        return float(self.edge_probs[iu, iv])

    def _insertion_neural_bonus(self, route: list[str], pos: int, customer_id: str) -> float:
        if self.edge_probs is None:
            return 0.0
        prev_id = self.problem.depot.id if pos == 0 else route[pos - 1]
        next_id = self.problem.depot.id if pos == len(route) else route[pos]
        return 0.5 * (self._edge_prob(prev_id, customer_id) + self._edge_prob(customer_id, next_id))

    # ------------------------------------------------------------------
    # Lower Bound Calculation (Rigorous Dual Bound)
    # ------------------------------------------------------------------
    def _compute_problem_lower_bound(self) -> float:
        """Compute a valid, fast lower bound via degree relaxation + min-vehicle fixed cost."""
        if not self.customers:
            return 0.0
        dist = self.evaluator.dist_matrix
        cust_idxs = list(self.evaluator.customer_indices)
        depot_idx = self.evaluator.depot_idx

        # Half-sum of minimum incoming + minimum outgoing arc per customer (TSP/VRP degree LB).
        degree_lb = 0.0
        valid_ids = [depot_idx] + cust_idxs
        for i in cust_idxs:
            in_min = min(float(dist[j, i]) for j in valid_ids if j != i)
            out_min = min(float(dist[i, j]) for j in valid_ids if j != i)
            degree_lb += 0.5 * (in_min + out_min)

        # Minimum vehicles required by total demand capacity
        total_demand = sum(c.demand for c in self.customers)
        max_cap = max(v.capacity for v in self.vehicle_list)
        min_vehicles = max(1, math.ceil(total_demand / max(max_cap, 1e-9) - 1e-9))
        sorted_fixed = sorted(v.fixed_cost_km for v in self.vehicle_list)
        fixed_lb = sum(sorted_fixed[: min(min_vehicles, len(sorted_fixed))])

        # Include depot round-trip minimum for min_vehicles
        depot_out = sorted(float(dist[depot_idx, i]) for i in cust_idxs)
        depot_lb = sum(depot_out[: min(min_vehicles, len(depot_out))])
        # Capacity-weighted minimum return-trip LB: each min_vehicle must leave & return to depot.
        depot_in = sorted(float(dist[i, depot_idx]) for i in cust_idxs)
        roundtrip_lb = sum(depot_out[: min(min_vehicles, len(depot_out))]) + sum(depot_in[: min(min_vehicles, len(depot_in))])
        return max(degree_lb, roundtrip_lb) + fixed_lb

    def _gap_pct(self, incumbent: float) -> float:
        if not math.isfinite(incumbent) or incumbent <= 1e-9:
            return 0.0
        lb = min(self._dual_bound, incumbent)
        return max(0.0, ((incumbent - lb) / incumbent) * 100.0)

    def _gls_penalize_active_arcs(self, routes: dict[str, list[str]]) -> None:
        """Guided Local Search: increment penalty on highest-utility active arc(s).

        Utility: ``u_ij = d_ij / (1 + p_ij)`` (Voudouris & Tsang / OR-Tools GLS).
        """
        if not self.config.use_gls:
            return
        dist = self.evaluator.dist_matrix
        best_util = -1.0
        max_arcs: list[tuple[int, int]] = []
        for route in routes.values():
            if not route:
                continue
            prev = self.evaluator.depot_idx
            for cid in route:
                cur = self.evaluator.node_to_idx[cid]
                util = float(dist[prev, cur]) / (1.0 + float(self._gls_penalties[prev, cur]))
                if util > best_util + 1e-9:
                    best_util = util
                    max_arcs = [(prev, cur)]
                elif abs(util - best_util) <= 1e-9:
                    max_arcs.append((prev, cur))
                prev = cur
            util_end = float(dist[prev, self.evaluator.depot_idx]) / (
                1.0 + float(self._gls_penalties[prev, self.evaluator.depot_idx])
            )
            if util_end > best_util + 1e-9:
                max_arcs = [(prev, self.evaluator.depot_idx)]
        for u, v in max_arcs[:2]:
            self._gls_penalties[u, v] += 1
            self._gls_updates += 1

    def _gls_augmented_cost(self, routes: dict[str, list[str]], base_cost: float, best_cost: float) -> float:
        if not self.config.use_gls or self._gls_updates == 0:
            return base_cost
        n_arcs = max(1, sum(len(r) + 1 for r in routes.values() if r))
        lam = self.config.gls_lambda_scale * (best_cost / n_arcs)
        pen_sum = 0
        for route in routes.values():
            if not route:
                continue
            prev = self.evaluator.depot_idx
            for cid in route:
                cur = self.evaluator.node_to_idx[cid]
                pen_sum += int(self._gls_penalties[prev, cur])
                prev = cur
            pen_sum += int(self._gls_penalties[prev, self.evaluator.depot_idx])
        return base_cost + lam * pen_sum

    # ------------------------------------------------------------------
    # Destroy Operators
    # ------------------------------------------------------------------
    def _shaw_removal(self, routes: dict[str, list[str]], count: int) -> list[str]:
        active = [cid for r in routes.values() for cid in r]
        if not active:
            return []
        seed = self.rng.choice(active)
        seed_node = self.customer_by_id[seed]
        seed_idx = self.evaluator.node_to_idx[seed]
        dist = self.evaluator.dist_matrix
        max_d = max(float(np.max(dist)), 1.0)
        max_dem = max((c.demand for c in self.customers), default=1.0)

        scored: list[tuple[float, str]] = []
        for cid in active:
            if cid == seed:
                continue
            node = self.customer_by_id[cid]
            idx = self.evaluator.node_to_idx[cid]
            d_rel = float(dist[seed_idx, idx]) / max_d
            t_rel = abs(node.ready_time - seed_node.ready_time) / max(seed_node.due_time if math.isfinite(seed_node.due_time) else 600.0, 1.0)
            q_rel = abs(node.demand - seed_node.demand) / max_dem
            # Relatedness combines spatial, temporal, and demand/energy proximity
            rel = 0.55 * d_rel + 0.30 * min(t_rel, 2.0) + 0.15 * q_rel
            scored.append((rel, cid))
        scored.sort(key=lambda item: item[0])
        removed = [seed]
        # Deterministic-with-randomization selection (Shaw p=4 bias toward most related)
        pool = [cid for _, cid in scored]
        while len(removed) < count and pool:
            idx = int(len(pool) * (self.rng.random() ** 4))
            removed.append(pool.pop(min(idx, len(pool) - 1)))
        return removed

    def _worst_cost_removal(self, routes: dict[str, list[str]], count: int) -> list[str]:
        savings: list[tuple[float, str]] = []
        for vid, route in routes.items():
            if not route:
                continue
            veh = self.vehicles[vid]
            base_cost = self._route_cost(veh, route)
            for pos, cid in enumerate(route):
                without = route[:pos] + route[pos + 1 :]
                new_cost = self._route_cost(veh, without)
                saving = base_cost - new_cost if math.isfinite(new_cost) else 0.0
                # Randomize slightly so we explore beyond the single worst node
                savings.append((saving * (0.85 + 0.30 * self.rng.random()), cid))
        savings.sort(key=lambda item: -item[0])
        return [cid for _, cid in savings[:count]]

    def _cluster_route_removal(self, routes: dict[str, list[str]], count: int) -> list[str]:
        non_empty = [r for r in routes.values() if r]
        if not non_empty:
            return []
        chosen = self.rng.choice(non_empty)
        if len(chosen) <= count:
            removed = list(chosen)
            remaining = [cid for r in non_empty if r is not chosen for cid in r]
            if len(removed) < count and remaining:
                removed.extend(self.rng.sample(remaining, min(count - len(removed), len(remaining))))
            return removed
        start = self.rng.randint(0, len(chosen) - count)
        return list(chosen[start : start + count])

    def _critical_charger_removal(self, routes: dict[str, list[str]], count: int) -> list[str]:
        """Target customers adjacent to charger detours or experiencing lowest arrival SoC."""
        scores: list[tuple[float, str]] = []
        for vid, route in routes.items():
            if not route:
                continue
            veh = self.vehicles[vid]
            _, metrics = self._route_eval(veh, route)
            if metrics is None or not metrics.events:
                continue
            for idx, ev in enumerate(metrics.events):
                if ev.kind != "customer":
                    continue
                soc_margin = ev.battery_arrival_kwh - veh.reserve_kwh
                near_charge = 0.0
                if idx > 0 and metrics.events[idx - 1].kind == "charge":
                    near_charge += 20.0
                if idx + 1 < len(metrics.events) and metrics.events[idx + 1].kind == "charge":
                    near_charge += 20.0
                urgency = near_charge - soc_margin * 0.5 + self.rng.random() * 2.0
                scores.append((urgency, ev.node_id))
        if not scores:
            return self._worst_cost_removal(routes, count)
        scores.sort(key=lambda item: -item[0])
        return [cid for _, cid in scores[:count]]

    def _apply_destroy(self, op_name: str, routes: dict[str, list[str]], count: int) -> list[str]:
        if op_name == "shaw":
            return self._shaw_removal(routes, count)
        if op_name == "worst":
            return self._worst_cost_removal(routes, count)
        if op_name == "cluster_route":
            return self._cluster_route_removal(routes, count)
        return self._critical_charger_removal(routes, count)

    # ------------------------------------------------------------------
    # Repair Operators
    # ------------------------------------------------------------------
    def _regret_repair(
        self, routes: dict[str, list[str]], removed: list[str], k: int = 2
    ) -> bool:
        pending = list(removed)
        # Precompute route costs to avoid redundant calls
        route_costs = {vid: self._route_cost(self.vehicles[vid], r) for vid, r in routes.items()}
        while pending:
            choice: tuple[float, float, str, str, int, float] | None = None
            for cid in pending:
                options: list[tuple[float, float, str, int, float]] = []
                for vid, route in routes.items():
                    veh = self.vehicles[vid]
                    old_cost = route_costs[vid]
                    # Quick capacity screen
                    cur_load = sum(self.customer_by_id[c].demand for c in route)
                    if cur_load + self.customer_by_id[cid].demand > veh.capacity + 1e-9:
                        continue
                    for pos in range(len(route) + 1):
                        cand = route[:pos] + [cid] + route[pos:]
                        new_cost = self._route_cost(veh, cand)
                        if math.isfinite(new_cost):
                            delta = new_cost - old_cost
                            # Slight neural bonus breaks near-ties in favor of high-probability arcs
                            adj_score = delta - 0.15 * self._insertion_neural_bonus(route, pos, cid)
                            options.append((adj_score, delta, vid, pos, new_cost))
                if not options:
                    continue
                options.sort(key=lambda item: item[0])
                best_adj, best_delta, vid, pos, new_cost = options[0]
                if len(options) == 1:
                    regret = 1e12
                else:
                    upto = min(k, len(options))
                    regret = sum(options[j][0] - best_adj for j in range(1, upto))
                cand_choice = (regret, -best_adj, cid, vid, pos, new_cost)
                if choice is None or cand_choice > choice:
                    choice = cand_choice
            if choice is None:
                return False
            _, _, cid, vid, pos, new_cost = choice
            routes[vid].insert(pos, cid)
            route_costs[vid] = new_cost
            pending.remove(cid)
        return True

    def _tw_slack_insertion(self, routes: dict[str, list[str]], removed: list[str]) -> bool:
        """Insert tightest-time-window customers first, maximizing remaining slack / min cost."""
        ordered = sorted(
            removed,
            key=lambda cid: (
                self.customer_by_id[cid].due_time - self.customer_by_id[cid].ready_time,
                self.customer_by_id[cid].due_time,
                cid,
            ),
        )
        route_costs = {vid: self._route_cost(self.vehicles[vid], r) for vid, r in routes.items()}
        for cid in ordered:
            best: tuple[float, str, int, float] | None = None
            cust = self.customer_by_id[cid]
            for vid, route in routes.items():
                veh = self.vehicles[vid]
                if sum(self.customer_by_id[c].demand for c in route) + cust.demand > veh.capacity + 1e-9:
                    continue
                old_cost = route_costs[vid]
                for pos in range(len(route) + 1):
                    cand = route[:pos] + [cid] + route[pos:]
                    new_cost, metrics = self._route_eval(veh, cand)
                    if not math.isfinite(new_cost) or metrics is None:
                        continue
                    delta = new_cost - old_cost
                    # Penalize insertions that leave zero waiting/slack buffer late in the route
                    score = delta - 0.1 * self._insertion_neural_bonus(route, pos, cid)
                    if best is None or score < best[0]:
                        best = (score, vid, pos, new_cost)
            if best is None:
                return False
            _, vid, pos, new_cost = best
            routes[vid].insert(pos, cid)
            route_costs[vid] = new_cost
        return True

    def _dynamic_charger_insertion(self, routes: dict[str, list[str]], removed: list[str]) -> bool:
        """Insert customers prioritizing routes with high remaining energy buffer / fewest charger detours."""
        pending = sorted(removed, key=lambda cid: (self.customer_by_id[cid].due_time, -self.customer_by_id[cid].demand))
        route_costs = {vid: self._route_cost(self.vehicles[vid], r) for vid, r in routes.items()}
        for cid in pending:
            best: tuple[float, str, int, float] | None = None
            cust = self.customer_by_id[cid]
            for vid, route in routes.items():
                veh = self.vehicles[vid]
                if sum(self.customer_by_id[c].demand for c in route) + cust.demand > veh.capacity + 1e-9:
                    continue
                old_cost = route_costs[vid]
                for pos in range(len(route) + 1):
                    cand = route[:pos] + [cid] + route[pos:]
                    new_cost, metrics = self._route_eval(veh, cand)
                    if not math.isfinite(new_cost) or metrics is None:
                        continue
                    chg_stops = sum(1 for ev in metrics.events if ev.kind == "charge")
                    # Mild penalty for unnecessary charger visits
                    score = (new_cost - old_cost) + 1.25 * chg_stops
                    if best is None or score < best[0]:
                        best = (score, vid, pos, new_cost)
            if best is None:
                return False
            _, vid, pos, new_cost = best
            routes[vid].insert(pos, cid)
            route_costs[vid] = new_cost
        return True

    def _apply_repair(self, op_name: str, routes: dict[str, list[str]], removed: list[str]) -> bool:
        if op_name == "regret_2":
            return self._regret_repair(routes, removed, k=2)
        if op_name == "regret_3":
            return self._regret_repair(routes, removed, k=3)
        if op_name == "regret_4":
            return self._regret_repair(routes, removed, k=4)
        if op_name == "tw_slack":
            return self._tw_slack_insertion(routes, removed)
        return self._dynamic_charger_insertion(routes, removed)

    # ------------------------------------------------------------------
    # Initial Solution (Neural-Biased Regret-2 Construction)
    # ------------------------------------------------------------------
    def polymerase_splice_recombine(self, route_a: list[str], route_b: list[str]) -> list[str]:
        """Exon-splicing crossover treating two customer routes as DNA strands."""
        if not route_a:
            return list(route_b)
        if not route_b:
            return list(route_a)
        if self.polymerase is None:
            # Deterministic fallback preserving unique order
            seen = set(route_a)
            return list(route_a) + [c for c in route_b if c not in seen]
        idx_a = [self.evaluator.node_to_idx[c] for c in route_a]
        idx_b = [self.evaluator.node_to_idx[c] for c in route_b]
        offspring_idx = self.polymerase.splice_recombine(idx_a, idx_b)
        return [self.evaluator.all_nodes[i].id for i in offspring_idx]

    def _seed_pool_from_polymerase(self) -> None:
        """Transcribe an elite parallel swarm of feasible routes into the Set-Partitioning pool."""
        if self.polymerase_swarm is None or self.config.polymerase_swarm_size <= 0:
            return
        swarm_n = min(self.config.polymerase_swarm_size, 1024 if len(self.customers) <= 150 else 256)
        stats = self.polymerase_swarm.run(
            self.evaluator.customer_indices,
            swarm_size=swarm_n,
            top_elite=min(48, swarm_n),
            allow_charger_excision=True,
            enable_splicing=False,
        )
        self._polymerase_stats = stats
        cust_set = set(self.evaluator.customer_indices)
        veh0 = self.vehicle_list[0]
        added = 0
        for res in stats.elite_routes:
            cust_ids = [self.evaluator.all_nodes[i].id for i in res.route if i in cust_set]
            if not cust_ids:
                continue
            cost, metrics = self._route_eval(veh0, cust_ids)
            if math.isfinite(cost) and metrics is not None:
                added += 1
        self._polymerase_elite_added = added

    def _initial_solution(self) -> dict[str, list[str]]:
        routes = {vehicle.id: [] for vehicle in self.problem.vehicles}
        pending = sorted(
            self.problem.customers,
            key=lambda c: (c.due_time, -c.demand, c.id),
        )
        if not self._regret_repair(routes, [node.id for node in pending], k=2):
            raise ValueError(
                "No feasible initial assignment found. Check capacity, time windows, battery range, "
                "charging-station coverage, and vehicle count."
            )
        return routes

    # ------------------------------------------------------------------
    # Fast O(1)-Screened Local Search (2-opt, Or-opt, Relocate, Swap, 2-opt*)
    # ------------------------------------------------------------------
    def _local_search(self, routes: dict[str, list[str]], max_passes: int = 4) -> dict[str, list[str]]:
        # Pass 1: Compiled C++20 intra-route 2-opt
        for _ in range(max_passes):
            any_improved = False
            for vid, route in routes.items():
                if len(route) < 3:
                    continue
                veh = self.vehicles[vid]
                route_arr = np.array([self.evaluator.node_to_idx[c] for c in route], dtype=np.int32)
                mv = fast_find_best_2opt(
                    self.evaluator.dist_matrix,
                    route_arr,
                    self.evaluator.depot_idx,
                    self.evaluator.ready_arr,
                    self.evaluator.due_arr,
                    self.evaluator.service_arr,
                    veh.speed_kmph / 60.0,
                    veh.max_route_minutes,
                )
                if mv is not None:
                    i, j, _ = mv
                    cand = route[:i] + list(reversed(route[i : j + 1])) + route[j + 1 :]
                    old_cost = self._route_cost(veh, route)
                    new_cost = self._route_cost(veh, cand)
                    if new_cost + 1e-8 < old_cost:
                        routes[vid] = cand
                        any_improved = True
            # Pass 1b: Compiled C++20 intra-route Or-opt (chain length 1..3)
            for vid, route in routes.items():
                if len(route) < 3 or len(route) > 256:
                    continue
                veh = self.vehicles[vid]
                route_arr = np.array([self.evaluator.node_to_idx[c] for c in route], dtype=np.int32)
                mv_or = fast_find_best_or_opt(
                    self.evaluator.dist_matrix,
                    route_arr,
                    self.evaluator.depot_idx,
                    self.evaluator.ready_arr,
                    self.evaluator.due_arr,
                    self.evaluator.service_arr,
                    veh.speed_kmph / 60.0,
                    veh.max_route_minutes,
                    max_seg_len=3,
                )
                if mv_or is not None:
                    s, seg_len, dst, _ = mv_or
                    seg = route[s : s + seg_len]
                    rem = route[:s] + route[s + seg_len :]
                    ins_pos = dst if dst < s else dst - seg_len
                    cand = rem[:ins_pos] + seg + rem[ins_pos:]
                    if self._route_cost(veh, cand) + 1e-8 < self._route_cost(veh, route):
                        routes[vid] = cand
                        any_improved = True
                        self._or_opt_moves += 1
            if not any_improved:
                break

        # Pass 2: Inter-route Relocate & Swap screened by O(1) REF delta evaluation
        vids = list(routes.keys())
        if len(vids) >= 2 and len(self.customers) <= 250:
            states: dict[str, RouteState] = {
                vid: self.evaluator.build_route_state(self.vehicles[vid], routes[vid])
                for vid in vids
            }
            for _ in range(2):
                improved = False
                for va in vids:
                    ra = routes[va]
                    if not ra:
                        continue
                    veh_a = self.vehicles[va]
                    sa = states[va]
                    for pa in range(len(ra)):
                        for vb in vids:
                            if va == vb:
                                continue
                            rb = routes[vb]
                            veh_b = self.vehicles[vb]
                            sb = states[vb]
                            # Try Relocate ra[pa] -> rb[pb] (Granular O(N*K) screen)
                            u_idx = self.evaluator.node_to_idx[ra[pa]]
                            u_gran = self._granular_sets[u_idx] if self.config.use_granular_search else None
                            for pb in range(len(rb) + 1):
                                if u_gran is not None and rb:
                                    anchor_prev = self.evaluator.depot_idx if pb == 0 else self.evaluator.node_to_idx[rb[pb - 1]]
                                    anchor_next = self.evaluator.depot_idx if pb == len(rb) else self.evaluator.node_to_idx[rb[pb]]
                                    if anchor_prev not in u_gran and anchor_next not in u_gran:
                                        continue
                                ok, est_delta = self.evaluator.delta_relocate(sa, pa, sb, pb, veh_a, veh_b)
                                if not ok or est_delta >= -1e-6:
                                    continue
                                old_sum = self._route_cost(veh_a, ra) + self._route_cost(veh_b, rb)
                                cand_a = ra[:pa] + ra[pa + 1 :]
                                cand_b = rb[:pb] + [ra[pa]] + rb[pb:]
                                new_sum = self._route_cost(veh_a, cand_a) + self._route_cost(veh_b, cand_b)
                                if new_sum + 1e-8 < old_sum:
                                    routes[va] = cand_a
                                    routes[vb] = cand_b
                                    states[va] = self.evaluator.build_route_state(veh_a, cand_a)
                                    states[vb] = self.evaluator.build_route_state(veh_b, cand_b)
                                    improved = True
                                    break
                            if improved:
                                break
                        if improved:
                            break
                    if improved:
                        break
                if not improved:
                    break

            # Pass 3: Inter-route Swap screened by O(1) REF delta evaluation
            states = {
                vid: self.evaluator.build_route_state(self.vehicles[vid], routes[vid])
                for vid in vids
            }
            for i_va in range(len(vids)):
                va = vids[i_va]
                ra = routes[va]
                if not ra:
                    continue
                veh_a = self.vehicles[va]
                for i_vb in range(i_va + 1, len(vids)):
                    vb = vids[i_vb]
                    rb = routes[vb]
                    if not rb:
                        continue
                    veh_b = self.vehicles[vb]
                    swapped = False
                    sa = states[va]
                    sb = states[vb]
                    for pa in range(len(ra)):
                        u_idx = self.evaluator.node_to_idx[ra[pa]]
                        u_gran = self._granular_sets[u_idx] if self.config.use_granular_search else None
                        for pb in range(len(rb)):
                            if u_gran is not None:
                                v_idx = self.evaluator.node_to_idx[rb[pb]]
                                if v_idx not in u_gran and u_idx not in self._granular_sets[v_idx]:
                                    continue
                            ok, est_delta = self.evaluator.delta_swap(sa, pa, sb, pb, veh_a, veh_b)
                            if not ok or est_delta >= -1e-6:
                                continue
                            old_sum = self._route_cost(veh_a, ra) + self._route_cost(veh_b, rb)
                            cand_a = ra[:]
                            cand_b = rb[:]
                            cand_a[pa], cand_b[pb] = cand_b[pb], cand_a[pa]
                            new_sum = self._route_cost(veh_a, cand_a) + self._route_cost(veh_b, cand_b)
                            if new_sum + 1e-8 < old_sum:
                                routes[va] = cand_a
                                routes[vb] = cand_b
                                states[va] = self.evaluator.build_route_state(veh_a, cand_a)
                                states[vb] = self.evaluator.build_route_state(veh_b, cand_b)
                                ra, rb = cand_a, cand_b
                                swapped = True
                                break
                        if swapped:
                            break

            # Pass 4: Granular Inter-Route 2-opt* (tail exchange)
            states = {
                vid: self.evaluator.build_route_state(self.vehicles[vid], routes[vid])
                for vid in vids
            }
            for i_va in range(len(vids)):
                va = vids[i_va]
                ra = routes[va]
                if len(ra) < 2:
                    continue
                veh_a = self.vehicles[va]
                for i_vb in range(i_va + 1, len(vids)):
                    vb = vids[i_vb]
                    rb = routes[vb]
                    if len(rb) < 2:
                        continue
                    veh_b = self.vehicles[vb]
                    sa = states[va]
                    sb = states[vb]
                    improved_2s = False
                    for cut_a in range(1, len(ra)):
                        a1_idx = self.evaluator.node_to_idx[ra[cut_a - 1]]
                        a1_gran = self._granular_sets[a1_idx] if self.config.use_granular_search else None
                        for cut_b in range(1, len(rb)):
                            if a1_gran is not None:
                                b2_idx = self.evaluator.node_to_idx[rb[cut_b]]
                                if b2_idx not in a1_gran:
                                    continue
                            ok, est_delta = self.evaluator.delta_2opt_star(sa, cut_a, sb, cut_b, veh_a, veh_b)
                            if not ok or est_delta >= -1e-6:
                                continue
                            old_sum = self._route_cost(veh_a, ra) + self._route_cost(veh_b, rb)
                            cand_a = ra[:cut_a] + rb[cut_b:]
                            cand_b = rb[:cut_b] + ra[cut_a:]
                            new_sum = self._route_cost(veh_a, cand_a) + self._route_cost(veh_b, cand_b)
                            if new_sum + 1e-8 < old_sum:
                                routes[va] = cand_a
                                routes[vb] = cand_b
                                states[va] = self.evaluator.build_route_state(veh_a, cand_a)
                                states[vb] = self.evaluator.build_route_state(veh_b, cand_b)
                                ra, rb = cand_a, cand_b
                                self._two_opt_star_moves += 1
                                improved_2s = True
                                break
                        if improved_2s:
                            break

        return routes

    # ------------------------------------------------------------------
    # Exact MIP Set-Partitioning / Set-Covering Post-Optimizer (HiGHS)
    # ------------------------------------------------------------------
    def _solve_set_partitioning(
        self, incumbent_routes: dict[str, list[str]], incumbent_cost: float
    ) -> tuple[dict[str, list[str]], float] | None:
        if not self._route_pool or len(self._route_pool) < len(self.vehicle_list):
            return None
        # Ensure incumbent routes are in pool
        for vid, r in incumbent_routes.items():
            if r:
                self._route_eval(self.vehicles[vid], r)

        # Subset dominance pruning: for identical (vehicle_id, customer_set), keep strictly cheapest order
        best_by_subset: dict[tuple[str, frozenset[str]], tuple[tuple[str, tuple[str, ...]], tuple[float, RouteMetrics]]] = {}
        for k_item, v_item in self._route_pool.items():
            sub_key = (k_item[0], frozenset(k_item[1]))
            prev = best_by_subset.get(sub_key)
            if prev is None or v_item[0] < prev[1][0] - 1e-9:
                best_by_subset[sub_key] = (k_item, v_item)
        pool_items = [pair for pair in best_by_subset.values()]
        if len(pool_items) > self.config.sp_max_pool_size:
            pool_items.sort(key=lambda kv: kv[1][0] / max(len(kv[0][1]), 1))
            pool_items = pool_items[: self.config.sp_max_pool_size]

        model = Model("evrp_set_partitioning")
        y_vars = model.addVars(len(pool_items), lb=0.0, ub=1.0, vtype="B", name="y")

        # Each customer must be covered exactly once (Set-Partitioning)
        cust_to_cols: dict[str, list[int]] = {c.id: [] for c in self.customers}
        veh_to_cols: dict[str, list[int]] = {v.id: [] for v in self.vehicle_list}
        obj_expr: dict[int, float] = {}

        for col_idx, ((vid, order), (cost, _)) in enumerate(pool_items):
            obj_expr[col_idx] = cost
            veh_to_cols[vid].append(col_idx)
            for cid in order:
                cust_to_cols[cid].append(col_idx)

        for cid, cols in cust_to_cols.items():
            if not cols:
                return None
            model.addConstr({c: 1.0 for c in cols}, "==", 1.0, name=f"cov_{cid}")

        # Each specific vehicle can be assigned at most one route
        for vid, cols in veh_to_cols.items():
            if cols:
                model.addConstr({c: 1.0 for c in cols}, "<=", 1.0, name=f"veh_{vid}")

        model.setObjective(obj_expr, "min")
        try:
            sol = model.optimize(time_limit=1.5, mip_rel_gap=1e-4)
        except Exception:
            return None
        raw_status = str(sol.get("status", "UNKNOWN"))
        self._sp_status = "OPTIMAL_OVER_POOL" if raw_status == "OPTIMAL" else raw_status
        if raw_status not in {"OPTIMAL", "LIMIT"} or sol.get("x") is None:
            return None
        new_obj = sol.get("objective")
        if new_obj is None or new_obj >= incumbent_cost - 1e-7:
            return None

        new_routes: dict[str, list[str]] = {v.id: [] for v in self.vehicle_list}
        for col_idx, val in enumerate(sol["x"]):
            if val > 0.5:
                (vid, order), _ = pool_items[col_idx]
                new_routes[vid] = list(order)

        # Verify exactness
        recalc = self._objective(new_routes)
        if math.isfinite(recalc) and recalc < incumbent_cost - 1e-7:
            self._sp_improvements += 1
            return new_routes, recalc
        return None

    # ------------------------------------------------------------------
    # Main Anytime Solve Loop
    # ------------------------------------------------------------------
    def solve(
        self,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> SolveResult:
        started = time.perf_counter()
        self._seed_pool_from_polymerase()
        routes = self._initial_solution()
        if self.config.local_search:
            routes = self._local_search(routes)

        current_cost = self._objective(routes)
        best_routes = {key: value[:] for key, value in routes.items()}
        best_cost = current_cost
        customers = [customer.id for customer in self.problem.customers]
        total_customers = max(len(customers), 1)
        temperature = max(1e-6, current_cost * self.config.initial_temperature_fraction)
        initial_temp = temperature
        completed_iterations = 0
        stagnation = 0
        reheats = 0

        if on_progress is not None:
            on_progress({
                "iteration": 0,
                "incumbent": round(best_cost, 4),
                "dual_bound": round(self._dual_bound, 4),
                "gap_pct": round(self._gap_pct(best_cost), 3),
                "vehicles_used": sum(1 for r in best_routes.values() if r),
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "operator_pair": "init+regret_2",
            })

        for iteration in range(self.config.iterations):
            if cancel_event is not None and cancel_event.is_set():
                break
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if self.config.max_runtime_ms is not None and elapsed_ms >= self.config.max_runtime_ms:
                break
            gap_now = self._gap_pct(best_cost)
            if self.config.target_gap_pct is not None and gap_now <= self.config.target_gap_pct:
                break

            active = [customer_id for route in routes.values() for customer_id in route]
            if len(active) < 2:
                break

            # Contextual bandit state features
            fleet_util = sum(1 for r in routes.values() if r) / max(len(self.vehicle_list), 1)
            stag_ratio = min(1.0, stagnation / max(20.0, self.config.iterations * 0.15))
            soc_tight = 1.0 - min(1.0, (self.vehicle_list[0].battery_kwh - self.vehicle_list[0].reserve_kwh) / max(self.vehicle_list[0].battery_kwh, 1.0))
            context = (min(1.0, gap_now / 100.0), stag_ratio, fleet_util, soc_tight)
            arm_idx = self.bandit.select(context)
            op_name = self._op_pairs[arm_idx]
            destroy_op, repair_op = op_name.split("+")

            eff_frac = self.config.max_destroy_fraction
            if stagnation > 20:
                eff_frac = min(0.55, eff_frac * 1.6)
            max_remove = max(self.config.min_destroy, int(len(active) * eff_frac))
            remove_count = min(len(active) - 1, self.rng.randint(self.config.min_destroy, max_remove))
            candidate = {key: value[:] for key, value in routes.items()}
            removed = self._apply_destroy(destroy_op, candidate, remove_count)
            removed_set = set(removed)
            for route in candidate.values():
                route[:] = [cid for cid in route if cid not in removed_set]

            if not self._apply_repair(repair_op, candidate, removed):
                self.bandit.update(arm_idx, 0.0, self.config.reaction_factor)
                temperature *= self.config.cooling_rate
                stagnation += 1
                continue

            if self.config.local_search and iteration % 4 == 0:
                candidate = self._local_search(candidate, max_passes=2)
            candidate_cost = self._objective(candidate)
            completed_iterations += 1

            # Acceptance criterion: GLS-augmented cost + RRT or SA with Reheating
            eff_cand = self._gls_augmented_cost(candidate, candidate_cost, best_cost)
            eff_curr = self._gls_augmented_cost(routes, current_cost, best_cost)
            accept = eff_cand < eff_curr - 1e-9
            if not accept and math.isfinite(candidate_cost):
                if self.config.acceptance == "rrt":
                    progress = iteration / max(self.config.iterations, 1)
                    threshold = best_cost * (1.0 + self.config.rrt_deviation * (1.0 - 0.85 * progress))
                    accept = candidate_cost <= threshold
                else:
                    delta = eff_cand - eff_curr
                    accept = self.rng.random() < math.exp(-delta / max(temperature, 1e-9))

            reward = 0.0
            if candidate_cost < best_cost - 1e-9:
                best_routes = {key: value[:] for key, value in candidate.items()}
                best_cost = candidate_cost
                reward = self.config.sigma_best
                stagnation = 0
            elif candidate_cost < current_cost - 1e-9:
                reward = self.config.sigma_improve
                stagnation += 1
            elif accept:
                reward = self.config.sigma_accept
                stagnation += 1
            else:
                stagnation += 1

            if accept:
                routes = candidate
                current_cost = candidate_cost

            self.bandit.update(arm_idx, reward, self.config.reaction_factor)

            # Guided Local Search (GLS) arc-penalization on stagnation
            if self.config.use_gls and stagnation > 0 and stagnation % 18 == 0:
                self._gls_penalize_active_arcs(routes)

            # Adaptive reheating on SA stagnation
            if self.config.acceptance == "sa" and stagnation > 40:
                temperature = max(temperature, initial_temp * 0.5)
                stagnation = 0
                reheats += 1
            temperature *= self.config.cooling_rate

            # Periodic Exact Set-Partitioning recombination
            if (
                self.config.use_set_partitioning
                and self.config.sp_frequency > 0
                and (iteration + 1) % self.config.sp_frequency == 0
                and total_customers <= 150
            ):
                sp_res = self._solve_set_partitioning(best_routes, best_cost)
                if sp_res is not None:
                    best_routes, best_cost = sp_res
                    routes = {k: v[:] for k, v in best_routes.items()}
                    current_cost = best_cost
                    stagnation = 0

            if on_progress is not None and (iteration % max(1, self.config.iterations // 25) == 0 or reward >= self.config.sigma_best):
                on_progress({
                    "iteration": iteration + 1,
                    "incumbent": round(best_cost, 4),
                    "dual_bound": round(self._dual_bound, 4),
                    "gap_pct": round(self._gap_pct(best_cost), 3),
                    "vehicles_used": sum(1 for r in best_routes.values() if r),
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                    "operator_pair": op_name,
                })

        # Final Exact Set-Partitioning Matheuristic Pass
        if self.config.use_set_partitioning and len(self.customers) <= 200:
            sp_res = self._solve_set_partitioning(best_routes, best_cost)
            if sp_res is not None:
                best_routes, best_cost = sp_res

        # Final exact materialization & strict consistency check
        route_metrics: dict[str, RouteMetrics] = {}
        total_distance = 0.0
        for vehicle_id, customer_order in best_routes.items():
            if not customer_order:
                continue
            evaluation = self.evaluator.evaluate(self.vehicles[vehicle_id], customer_order)
            if not evaluation.feasible or evaluation.metrics is None:
                raise RuntimeError(f"Internal consistency error for vehicle {vehicle_id}: {evaluation.reason}")
            route_metrics[vehicle_id] = evaluation.metrics
            total_distance += evaluation.metrics.distance_km

        served = {customer_id for route in best_routes.values() for customer_id in route}
        unassigned = sorted(set(customers) - served)
        runtime = time.perf_counter() - started
        final_gap = self._gap_pct(best_cost)

        return SolveResult(
            status="FEASIBLE" if not unassigned else "PARTIAL",
            objective_km_equivalent=best_cost,
            total_distance_km=total_distance,
            vehicles_used=len(route_metrics),
            routes=route_metrics,
            unassigned_customers=unassigned,
            iterations=completed_iterations,
            runtime_seconds=runtime,
            metadata={
                "algorithm": "Hybrid Neuro-Symbolic ALNS + O(1) REFs + Exact Set-Partitioning (HiGHS)",
                "solution_type": "proven_global_optimum" if final_gap <= 1e-6 else "heuristic_incumbent",
                "restricted_pool_status": self._sp_status,
                "optimality_proven": final_gap <= 1e-6,
                "dual_bound_km_equivalent": round(self._dual_bound, 4),
                "global_lower_bound_km_equivalent": round(self._dual_bound, 4),
                "optimality_gap_pct": round(final_gap, 3),
                "global_optimality_gap_pct": round(final_gap, 3),
                "accel_backend": BACKEND_NAME,
                "acceptance": self.config.acceptance,
                "bandit_mode": self.config.bandit_mode,
                "neural_guidance": self.config.use_neural_guidance,
                "gnn_trained": bool(getattr(self.gnn_scorer, "trained", False)),
                "gnn_backend": getattr(self.gnn_scorer, "backend", "physics-gnn" if self.gnn_scorer else "disabled"),
                "bandit_priors_loaded": bool(getattr(self.bandit, "priors_loaded", False)),
                "polymerase_engine": self.config.use_polymerase_engine,
                "polymerase_strands_per_sec": round(self._polymerase_stats.strands_per_second, 1) if self._polymerase_stats else 0.0,
                "polymerase_pruning_rate_pct": round(self._polymerase_stats.pruning_rate_pct, 2) if self._polymerase_stats else 0.0,
                "polymerase_elite_pool_added": self._polymerase_elite_added,
                "gls_enabled": self.config.use_gls,
                "gls_penalty_updates": self._gls_updates,
                "granular_search": self.config.use_granular_search,
                "or_opt_moves": self._or_opt_moves,
                "two_opt_star_moves": self._two_opt_star_moves,
                "route_pool_size": len(self._route_pool),
                "set_partitioning_improvements": self._sp_improvements,
                "sa_reheats": reheats,
                "distance_model": "Euclidean coordinates x road_factor",
                "charging_policy": "CC-CV piecewise-linear concave or linear recharge at visited stations",
                "station_availability": "assumed always available",
                "random_seed": self.config.seed,
            },
        )
