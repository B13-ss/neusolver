from __future__ import annotations

import heapq
from dataclasses import dataclass
from math import hypot

import numpy as np

from ._accel import (
    BACKEND_NAME,
    compute_distance_and_grade_matrices,
    fast_delta_2opt_dist,
    fast_delta_relocate_dist,
)
from .models import Node, Problem, RouteMetrics, SolveResult, StopEvent, Vehicle, cc_cv_charging_minutes


@dataclass(slots=True)
class Evaluation:
    feasible: bool
    metrics: RouteMetrics | None = None
    reason: str | None = None


@dataclass(slots=True)
class RouteState:
    """Forward and backward Resource Extension Function (REF) arrays for O(1) move evaluation.

    Indices correspond to ``[depot, c_0, c_1, ..., c_{k-1}, depot]`` so ``len == k + 2``.
    """

    vehicle_id: str
    nodes: np.ndarray  # int32 node indices including leading/trailing depot
    earliest_arrival: np.ndarray  # float64: forward earliest service-start time (min)
    latest_feasible_arrival: np.ndarray  # float64: backward latest feasible service-start time (min)
    min_battery_required: np.ndarray  # float64: backward min energy above reserve needed to finish
    max_battery_achievable: np.ndarray  # float64: forward upper bound on energy above reserve
    cumulative_load: np.ndarray  # float64: prefix delivered demand
    cumulative_dist: np.ndarray  # float64: prefix direct distance (km)
    total_load: float
    total_dist: float
    tw_feasible: bool


class RouteEvaluator:
    """Exact feasibility checker and O(1) REF delta evaluator for EVRPTW-NL.

    Supports:
    - Contiguous Structure-of-Arrays (SoA) distance and grade matrices.
    - Load- and road-grade-dependent energy consumption when ``vehicle.energy_load_factor > 0``.
    - Linear or piecewise-linear concave CC-CV fast charging curves.
    - O(1) amortized delta evaluation for 2-opt, 2-opt*, Or-opt, Relocate, and Swap moves.
    - Exact shortest-path charging station insertion with one-stop look-ahead.
    - Strict mathematical & physical verification (``verify_strict``).
    """

    def __init__(self, problem: Problem):
        self.problem = problem
        self.stations = problem.stations
        self.accel_backend = BACKEND_NAME

        # Build canonical node index table: [depot, customers..., stations...]
        self.all_nodes: tuple[Node, ...] = (problem.depot,) + problem.customers + problem.stations
        self.node_to_idx: dict[str, int] = {node.id: i for i, node in enumerate(self.all_nodes)}
        self.depot_idx: int = 0
        self.customer_indices: tuple[int, ...] = tuple(
            range(1, 1 + len(problem.customers))
        )
        self.station_indices: tuple[int, ...] = tuple(
            range(1 + len(problem.customers), len(self.all_nodes))
        )
        self._customer_by_id: dict[str, Node] = problem.customer_by_id
        self._vehicle_by_id: dict[str, Vehicle] = {v.id: v for v in problem.vehicles}

        # Contiguous SoA node arrays
        n = len(self.all_nodes)
        self.x_arr = np.ascontiguousarray([node.x for node in self.all_nodes], dtype=np.float64)
        self.y_arr = np.ascontiguousarray([node.y for node in self.all_nodes], dtype=np.float64)
        self.elev_arr = np.ascontiguousarray([node.elevation_m for node in self.all_nodes], dtype=np.float64)
        self.demand_arr = np.ascontiguousarray([node.demand for node in self.all_nodes], dtype=np.float64)
        self.ready_arr = np.ascontiguousarray([node.ready_time for node in self.all_nodes], dtype=np.float64)
        self.due_arr = np.ascontiguousarray([node.due_time for node in self.all_nodes], dtype=np.float64)
        self.service_arr = np.ascontiguousarray([node.service_minutes for node in self.all_nodes], dtype=np.float64)
        self.charge_kw_arr = np.ascontiguousarray(
            [node.charging_power_kw or 0.0 for node in self.all_nodes], dtype=np.float64
        )

        # Compiled distance (km) and grade (m/m) matrices
        self.dist_matrix, self.grade_matrix = compute_distance_and_grade_matrices(
            self.x_arr, self.y_arr, self.elev_arr, float(problem.road_factor)
        )

        # Precompute nearest charging station distance for fast admissible lower bounds
        if self.station_indices:
            st_idx = np.array(self.station_indices, dtype=np.int32)
            self.nearest_station_dist = np.min(self.dist_matrix[:, st_idx], axis=1)
            self.nearest_station_idx = st_idx[np.argmin(self.dist_matrix[:, st_idx], axis=1)]
        else:
            self.nearest_station_dist = np.full(n, np.inf, dtype=np.float64)
            self.nearest_station_idx = np.full(n, -1, dtype=np.int32)

        # Lightweight cache for exact charging paths: (vehicle_id, start_idx, target_idx, avail_key, next_idx)
        self._path_cache: dict[tuple[str, int, int, int, int], list[int] | None] = {}

    def distance(self, a: Node, b: Node) -> float:
        ia = self.node_to_idx.get(a.id)
        ib = self.node_to_idx.get(b.id)
        if ia is not None and ib is not None:
            return float(self.dist_matrix[ia, ib])
        return hypot(a.x - b.x, a.y - b.y) * self.problem.road_factor

    def leg_energy_kwh(self, i_idx: int, j_idx: int, remaining_load: float, vehicle: Vehicle) -> float:
        """Compute leg energy consumption (kWh) with optional load- and grade-dependence.

        When ``vehicle.energy_load_factor == 0.0`` and node elevations are zero, reduces
        identically to ``distance_km * vehicle.consumption_kwh_per_km``.
        """
        km = float(self.dist_matrix[i_idx, j_idx])
        if km <= 0.0:
            return 0.0
        base = km * vehicle.consumption_kwh_per_km
        if vehicle.energy_load_factor <= 0.0:
            return base
        load_ratio = max(0.0, min(1.5, remaining_load / vehicle.capacity))
        load_mult = 1.0 + vehicle.energy_load_factor * load_ratio
        # Potential energy term from road grade (m/m), clipped for regenerative efficiency.
        grade = float(self.grade_matrix[i_idx, j_idx])
        total_mass_kg = vehicle.curb_weight_kg + max(0.0, remaining_load) * vehicle.load_weight_kg_per_unit
        delta_h_m = grade * km * 1000.0
        # 1 kWh = 3.6e6 J; g = 9.81 m/s^2; drivetrain efficiency ~ 0.85, regen ~ 0.35
        if delta_h_m >= 0.0:
            grade_kwh = (total_mass_kg * 9.81 * delta_h_m) / (3.6e6 * 0.85)
        else:
            grade_kwh = (total_mass_kg * 9.81 * delta_h_m * 0.35) / 3.6e6
        return max(0.05 * base, base * load_mult + grade_kwh)

    def _energy(self, km: float, vehicle: Vehicle) -> float:
        return km * vehicle.consumption_kwh_per_km

    def charging_duration_minutes(
        self, start_kwh: float, target_kwh: float, station: Node, vehicle: Vehicle
    ) -> float:
        assert station.charging_power_kw is not None
        return cc_cv_charging_minutes(
            start_kwh=start_kwh,
            target_kwh=target_kwh,
            battery_kwh=vehicle.battery_kwh,
            station_power_kw=station.charging_power_kw,
            curve=vehicle.charging_curve,
        )

    # ------------------------------------------------------------------
    # O(1) REF State Builder & Concatenation Delta Evaluation
    # ------------------------------------------------------------------
    def build_route_state(self, vehicle: Vehicle, route_ids: list[str] | tuple[str, ...]) -> RouteState:
        """Build forward and backward REF arrays in O(k) time for O(1) move queries."""
        k = len(route_ids)
        nodes = np.empty(k + 2, dtype=np.int32)
        nodes[0] = self.depot_idx
        nodes[k + 1] = self.depot_idx
        for idx, cid in enumerate(route_ids):
            nodes[idx + 1] = self.node_to_idx[cid]

        earliest = np.empty(k + 2, dtype=np.float64)
        latest = np.empty(k + 2, dtype=np.float64)
        min_bat = np.zeros(k + 2, dtype=np.float64)
        max_bat = np.zeros(k + 2, dtype=np.float64)
        cum_load = np.zeros(k + 2, dtype=np.float64)
        cum_dist = np.zeros(k + 2, dtype=np.float64)

        speed_kmpm = vehicle.speed_kmph / 60.0
        usable = vehicle.battery_kwh - vehicle.reserve_kwh
        init_usable = vehicle.initial_charge_kwh - vehicle.reserve_kwh

        # Forward pass
        earliest[0] = float(self.ready_arr[self.depot_idx])
        max_bat[0] = init_usable
        tw_ok = True
        for p in range(1, k + 2):
            u = int(nodes[p - 1])
            v = int(nodes[p])
            d = float(self.dist_matrix[u, v])
            t_travel = d / speed_kmpm
            arr = earliest[p - 1] + float(self.service_arr[u]) + t_travel
            if arr > float(self.due_arr[v]) + 1e-8:
                tw_ok = False
            earliest[p] = max(arr, float(self.ready_arr[v]))
            cum_load[p] = cum_load[p - 1] + float(self.demand_arr[v])
            cum_dist[p] = cum_dist[p - 1] + d
            e = d * vehicle.consumption_kwh_per_km
            # Upper bound assuming recharge opportunity if station exists
            rem = max_bat[p - 1] - e
            max_bat[p] = rem if rem >= 0.0 else (usable if self.station_indices else rem)

        if earliest[k + 1] > vehicle.max_route_minutes + 1e-8:
            tw_ok = False

        # Backward pass
        depot_due = min(float(self.due_arr[self.depot_idx]), vehicle.max_route_minutes)
        latest[k + 1] = depot_due
        min_bat[k + 1] = 0.0
        for p in range(k, -1, -1):
            u = int(nodes[p])
            v = int(nodes[p + 1])
            d = float(self.dist_matrix[u, v])
            t_travel = d / speed_kmpm
            latest_start = latest[p + 1] - t_travel - float(self.service_arr[u])
            latest[p] = min(float(self.due_arr[u]), latest_start)
            e = d * vehicle.consumption_kwh_per_km
            need = min_bat[p + 1] + e
            min_bat[p] = min(need, usable) if self.station_indices else need

        return RouteState(
            vehicle_id=vehicle.id,
            nodes=nodes,
            earliest_arrival=earliest,
            latest_feasible_arrival=latest,
            min_battery_required=min_bat,
            max_battery_achievable=max_bat,
            cumulative_load=cum_load,
            cumulative_dist=cum_dist,
            total_load=float(cum_load[k + 1]),
            total_dist=float(cum_dist[k + 1]),
            tw_feasible=tw_ok,
        )

    def delta_2opt(self, state: RouteState, i: int, j: int, vehicle: Vehicle) -> tuple[bool, float]:
        """O(1) distance delta and fast feasibility screen for reversing customer slice [i, j].

        ``i`` and ``j`` are 0-based customer positions (0 <= i < j < len(route)).
        """
        nodes = state.nodes
        n_cust = nodes.shape[0] - 2
        if not (0 <= i < j < n_cust):
            return False, float("inf")
        pi = i + 1
        pj = j + 1
        prev_n = int(nodes[pi - 1])
        ni = int(nodes[pi])
        nj = int(nodes[pj])
        next_n = int(nodes[pj + 1])
        delta_d = fast_delta_2opt_dist(self.dist_matrix, prev_n, ni, nj, next_n)
        # O(1) time-window screen at seam edges
        speed_kmpm = vehicle.speed_kmph / 60.0
        arr_nj = float(state.earliest_arrival[pi - 1]) + float(self.service_arr[prev_n]) + float(self.dist_matrix[prev_n, nj]) / speed_kmpm
        if arr_nj > float(self.due_arr[nj]) + 1e-8:
            return False, float("inf")
        # Rough battery-budget upper bound screen if no charging stations exist
        if not self.station_indices:
            new_dist = state.total_dist + delta_d
            if new_dist * vehicle.consumption_kwh_per_km > (vehicle.initial_charge_kwh - vehicle.reserve_kwh) + 1e-8:
                return False, float("inf")
        return True, delta_d

    def delta_or_opt(
        self, state: RouteState, start: int, length: int, insert_before: int, vehicle: Vehicle
    ) -> tuple[bool, float]:
        """O(1) distance delta and TW screen for relocating contiguous chain [start, start+length)."""
        nodes = state.nodes
        n_cust = nodes.shape[0] - 2
        if length < 1 or start < 0 or start + length > n_cust:
            return False, float("inf")
        if insert_before < 0 or insert_before > n_cust:
            return False, float("inf")
        if start <= insert_before <= start + length:
            return False, float("inf")

        ps = start + 1
        pe = start + length  # inclusive in state.nodes
        p_dst = insert_before + 1

        src_prev = int(nodes[ps - 1])
        chain_first = int(nodes[ps])
        chain_last = int(nodes[pe])
        src_next = int(nodes[pe + 1])

        dst_prev = int(nodes[p_dst - 1])
        dst_next = int(nodes[p_dst])

        d = self.dist_matrix
        removed = float(d[src_prev, chain_first] + d[chain_last, src_next] - d[src_prev, src_next])
        added = float(d[dst_prev, chain_first] + d[chain_last, dst_next] - d[dst_prev, dst_next])
        delta_d = added - removed

        speed_kmpm = vehicle.speed_kmph / 60.0
        if p_dst < ps:
            arr_cf = float(state.earliest_arrival[p_dst - 1]) + float(self.service_arr[dst_prev]) + float(d[dst_prev, chain_first]) / speed_kmpm
            if arr_cf > float(self.due_arr[chain_first]) + 1e-8:
                return False, float("inf")
        else:
            arr_sn = float(state.earliest_arrival[ps - 1]) + float(self.service_arr[src_prev]) + float(d[src_prev, src_next]) / speed_kmpm
            if arr_sn > float(self.due_arr[src_next]) + 1e-8:
                return False, float("inf")
        return True, delta_d

    def delta_relocate(
        self,
        state_src: RouteState,
        src_pos: int,
        state_dst: RouteState,
        dst_pos: int,
        vehicle_src: Vehicle,
        vehicle_dst: Vehicle,
    ) -> tuple[bool, float]:
        """O(1) feasibility screen and objective delta for relocating one customer between routes."""
        ns = state_src.nodes
        nd = state_dst.nodes
        if src_pos < 0 or src_pos >= ns.shape[0] - 2:
            return False, float("inf")
        if dst_pos < 0 or dst_pos > nd.shape[0] - 2:
            return False, float("inf")
        if state_src.vehicle_id == state_dst.vehicle_id:
            if dst_pos == src_pos or dst_pos == src_pos + 1:
                return False, float("inf")
            return self.delta_or_opt(state_src, src_pos, 1, dst_pos, vehicle_src)

        u = int(ns[src_pos + 1])
        u_demand = float(self.demand_arr[u])
        if state_dst.total_load + u_demand > vehicle_dst.capacity + 1e-9:
            return False, float("inf")

        src_prev = int(ns[src_pos])
        src_next = int(ns[src_pos + 2])
        dst_prev = int(nd[dst_pos])
        dst_next = int(nd[dst_pos + 1])

        delta_d = fast_delta_relocate_dist(self.dist_matrix, src_prev, u, src_next, dst_prev, dst_next)

        # O(1) TW check at destination seam
        speed_dst = vehicle_dst.speed_kmph / 60.0
        arr_u = float(state_dst.earliest_arrival[dst_pos]) + float(self.service_arr[dst_prev]) + float(self.dist_matrix[dst_prev, u]) / speed_dst
        if arr_u > float(self.due_arr[u]) + 1e-8:
            return False, float("inf")
        dep_u = max(arr_u, float(self.ready_arr[u])) + float(self.service_arr[u])
        arr_next = dep_u + float(self.dist_matrix[u, dst_next]) / speed_dst
        if arr_next > float(state_dst.latest_feasible_arrival[dst_pos + 1]) + 1e-8:
            return False, float("inf")

        # Include vehicle fixed cost delta if emptying src or activating dst
        fixed_delta = 0.0
        if ns.shape[0] == 3:  # src becomes empty
            fixed_delta -= vehicle_src.fixed_cost_km
        if nd.shape[0] == 2:  # dst becomes active
            fixed_delta += vehicle_dst.fixed_cost_km
        return True, delta_d + fixed_delta

    def delta_swap(
        self,
        state_a: RouteState,
        pos_a: int,
        state_b: RouteState,
        pos_b: int,
        vehicle_a: Vehicle,
        vehicle_b: Vehicle,
    ) -> tuple[bool, float]:
        """O(1) feasibility screen and distance delta for swapping customer ``pos_a`` and ``pos_b``."""
        na = state_a.nodes
        nb = state_b.nodes
        if not (0 <= pos_a < na.shape[0] - 2 and 0 <= pos_b < nb.shape[0] - 2):
            return False, float("inf")
        u = int(na[pos_a + 1])
        v = int(nb[pos_b + 1])
        same = state_a.vehicle_id == state_b.vehicle_id
        if same and pos_a == pos_b:
            return False, float("inf")

        if not same:
            du = float(self.demand_arr[u])
            dv = float(self.demand_arr[v])
            if state_a.total_load - du + dv > vehicle_a.capacity + 1e-9:
                return False, float("inf")
            if state_b.total_load - dv + du > vehicle_b.capacity + 1e-9:
                return False, float("inf")

        d = self.dist_matrix
        pa = int(na[pos_a])
        qa = int(na[pos_a + 2])
        pb = int(nb[pos_b])
        qb = int(nb[pos_b + 2])

        if same and abs(pos_a - pos_b) == 1:
            if pos_a > pos_b:
                pos_a, pos_b = pos_b, pos_a
                u, v = v, u
                pa = int(na[pos_a])
                qb = int(nb[pos_b + 2])
            old_d = float(d[pa, u] + d[u, v] + d[v, qb])
            new_d = float(d[pa, v] + d[v, u] + d[u, qb])
            return True, new_d - old_d

        old_d = float(d[pa, u] + d[u, qa] + d[pb, v] + d[v, qb])
        new_d = float(d[pa, v] + d[v, qa] + d[pb, u] + d[u, qb])

        speed_a = vehicle_a.speed_kmph / 60.0
        speed_b = vehicle_b.speed_kmph / 60.0
        arr_v_a = float(state_a.earliest_arrival[pos_a]) + float(self.service_arr[pa]) + float(d[pa, v]) / speed_a
        if arr_v_a > float(self.due_arr[v]) + 1e-8:
            return False, float("inf")
        arr_u_b = float(state_b.earliest_arrival[pos_b]) + float(self.service_arr[pb]) + float(d[pb, u]) / speed_b
        if arr_u_b > float(self.due_arr[u]) + 1e-8:
            return False, float("inf")
        return True, new_d - old_d

    def delta_2opt_star(
        self,
        state_a: RouteState,
        cut_a: int,
        state_b: RouteState,
        cut_b: int,
        vehicle_a: Vehicle,
        vehicle_b: Vehicle,
    ) -> tuple[bool, float]:
        """O(1) feasibility screen and distance delta for inter-route 2-opt* tail exchange.

        Exchanges tails after ``cut_a`` (0..len_a) and ``cut_b`` (0..len_b).
        """
        na = state_a.nodes
        nb = state_b.nodes
        la = na.shape[0] - 2
        lb = nb.shape[0] - 2
        if not (0 <= cut_a <= la and 0 <= cut_b <= lb):
            return False, float("inf")

        load_a_new = float(state_a.cumulative_load[cut_a]) + (state_b.total_load - float(state_b.cumulative_load[cut_b]))
        load_b_new = float(state_b.cumulative_load[cut_b]) + (state_a.total_load - float(state_a.cumulative_load[cut_a]))
        if load_a_new > vehicle_a.capacity + 1e-9 or load_b_new > vehicle_b.capacity + 1e-9:
            return False, float("inf")

        a1 = int(na[cut_a])
        a2 = int(na[cut_a + 1])
        b1 = int(nb[cut_b])
        b2 = int(nb[cut_b + 1])

        d = self.dist_matrix
        old_d = float(d[a1, a2] + d[b1, b2])
        new_d = float(d[a1, b2] + d[b1, a2])

        speed_a = vehicle_a.speed_kmph / 60.0
        speed_b = vehicle_b.speed_kmph / 60.0
        arr_b2 = float(state_a.earliest_arrival[cut_a]) + float(self.service_arr[a1]) + float(d[a1, b2]) / speed_a
        if arr_b2 > float(state_b.latest_feasible_arrival[cut_b + 1]) + 1e-8:
            return False, float("inf")
        arr_a2 = float(state_b.earliest_arrival[cut_b]) + float(self.service_arr[b1]) + float(d[b1, a2]) / speed_b
        if arr_a2 > float(state_a.latest_feasible_arrival[cut_a + 1]) + 1e-8:
            return False, float("inf")
        return True, new_d - old_d

    # ------------------------------------------------------------------
    # Exact Dijkstra Charging Pathfinder (with cache & one-stop look-ahead)
    # ------------------------------------------------------------------
    def _charging_path(
        self,
        start: Node,
        target: Node,
        available_kwh: float,
        vehicle: Vehicle,
        next_target: Node | None = None,
        remaining_load: float = 0.0,
    ) -> list[Node] | None:
        """Find a shortest feasible path using one-stop look-ahead before skipping a charger."""
        if available_kwh + 1e-9 < 0:
            return None

        start_idx = self.node_to_idx[start.id]
        target_idx = self.node_to_idx[target.id]
        next_idx = self.node_to_idx[next_target.id] if next_target is not None else -1

        # Cache only when load-independent energy mode is active (exact key).
        use_cache = vehicle.energy_load_factor == 0.0
        cache_key = (vehicle.id, start_idx, target_idx, int(round(available_kwh * 1e4)), next_idx)
        if use_cache and cache_key in self._path_cache:
            cached = self._path_cache[cache_key]
            return None if cached is None else [self.all_nodes[i] for i in cached]

        usable = vehicle.battery_kwh - vehicle.reserve_kwh
        direct_km = float(self.dist_matrix[start_idx, target_idx])
        direct_energy = self.leg_energy_kwh(start_idx, target_idx, remaining_load, vehicle)
        direct_is_feasible = direct_energy <= available_kwh + 1e-9
        direct_has_escape = True
        if direct_is_feasible and next_target is not None and target.kind != "depot":
            remaining_after_target = available_kwh - direct_energy
            direct_has_escape = self._charging_path(
                target,
                next_target,
                remaining_after_target,
                vehicle,
                next_target=None,
                remaining_load=max(0.0, remaining_load - target.demand),
            ) is not None
        if direct_is_feasible and direct_has_escape:
            if use_cache:
                self._path_cache[cache_key] = [target_idx]
            return [target]

        if not self.station_indices:
            if use_cache:
                self._path_cache[cache_key] = None
            return None

        best: dict[int, float] = {}
        previous: dict[int, int] = {}
        heap: list[tuple[float, int]] = []

        for s_idx in self.station_indices:
            km = float(self.dist_matrix[start_idx, s_idx])
            energy = self.leg_energy_kwh(start_idx, s_idx, remaining_load, vehicle)
            if energy <= available_kwh + 1e-9:
                best[s_idx] = km
                previous[s_idx] = -1
                heapq.heappush(heap, (km, s_idx))

        if direct_is_feasible and direct_has_escape:
            best[target_idx] = direct_km
            previous[target_idx] = -1
            heapq.heappush(heap, (direct_km, target_idx))

        visited: set[int] = set()
        candidates = self.station_indices + (target_idx,)
        while heap:
            distance_so_far, node_idx = heapq.heappop(heap)
            if node_idx in visited:
                continue
            visited.add(node_idx)
            if node_idx == target_idx:
                path_idxs: list[int] = []
                cursor = node_idx
                while cursor != -1:
                    path_idxs.append(cursor)
                    cursor = previous[cursor]
                path_idxs.reverse()
                if use_cache:
                    self._path_cache[cache_key] = path_idxs
                return [self.all_nodes[i] for i in path_idxs]

            for next_id in candidates:
                if next_id == node_idx or next_id in visited:
                    continue
                km = float(self.dist_matrix[node_idx, next_id])
                if self.leg_energy_kwh(node_idx, next_id, remaining_load, vehicle) > usable + 1e-9:
                    continue
                cand_dist = distance_so_far + km
                if cand_dist + 1e-9 < best.get(next_id, float("inf")):
                    best[next_id] = cand_dist
                    previous[next_id] = node_idx
                    heapq.heappush(heap, (cand_dist, next_id))

        if use_cache:
            self._path_cache[cache_key] = None
        return None

    def evaluate(self, vehicle: Vehicle, customer_order: list[str] | tuple[str, ...]) -> Evaluation:
        customers = self._customer_by_id
        if len(customer_order) != len(set(customer_order)):
            return Evaluation(False, reason="duplicate customer in route")
        if any(customer_id not in customers for customer_id in customer_order):
            return Evaluation(False, reason="unknown customer in route")
        if not customer_order:
            return Evaluation(True, RouteMetrics(
                vehicle_id=vehicle.id, customer_order=[], distance_km=0.0,
                drive_minutes=0.0, charging_minutes=0.0, waiting_minutes=0.0,
                service_minutes=0.0, finish_minutes=0.0, energy_used_kwh=0.0,
                load=0.0, events=[]
            ))

        load = sum(customers[customer_id].demand for customer_id in customer_order)
        if load > vehicle.capacity + 1e-9:
            return Evaluation(False, reason="vehicle capacity exceeded")

        current = self.problem.depot
        current_idx = self.depot_idx
        battery = vehicle.initial_charge_kwh
        time_min = 0.0
        distance_km = drive_min = charge_min = wait_min = service_min = energy_used = 0.0
        events: list[StopEvent] = [StopEvent(
            node_id=current.id, kind="depot", arrival_min=0.0, departure_min=0.0,
            battery_arrival_kwh=battery, battery_departure_kwh=battery, load_after=0.0
        )]

        targets = [customers[customer_id] for customer_id in customer_order] + [self.problem.depot]
        delivered = 0.0
        remaining_load = load
        for target_index, target in enumerate(targets):
            next_target = targets[target_index + 1] if target_index + 1 < len(targets) else None
            path = self._charging_path(
                current, target, battery - vehicle.reserve_kwh, vehicle,
                next_target=next_target, remaining_load=remaining_load,
            )
            if path is None:
                return Evaluation(False, reason=f"battery/charger path unavailable: {current.id}->{target.id}")
            for waypoint in path:
                wp_idx = self.node_to_idx[waypoint.id]
                leg_km = float(self.dist_matrix[current_idx, wp_idx])
                leg_energy = self.leg_energy_kwh(current_idx, wp_idx, remaining_load, vehicle)
                if battery - leg_energy < vehicle.reserve_kwh - 1e-8:
                    return Evaluation(False, reason=f"battery reserve violated on {current.id}->{waypoint.id}")
                arrival_battery = battery - leg_energy
                leg_minutes = (leg_km / vehicle.speed_kmph) * 60.0
                time_min += leg_minutes
                distance_km += leg_km
                drive_min += leg_minutes
                energy_used += leg_energy
                battery = arrival_battery

                if waypoint.kind == "station":
                    arrival_time = time_min
                    duration = self.charging_duration_minutes(
                        battery, vehicle.battery_kwh, waypoint, vehicle
                    )
                    time_min += duration
                    charge_min += duration
                    events.append(StopEvent(
                        node_id=waypoint.id, kind="charge", arrival_min=arrival_time,
                        departure_min=time_min, battery_arrival_kwh=arrival_battery,
                        battery_departure_kwh=vehicle.battery_kwh, load_after=delivered
                    ))
                    battery = vehicle.battery_kwh
                elif waypoint.kind == "customer":
                    arrival_time = time_min
                    if time_min > waypoint.due_time + 1e-8:
                        return Evaluation(False, reason=f"time window missed at {waypoint.id}")
                    if time_min < waypoint.ready_time:
                        waiting = waypoint.ready_time - time_min
                        time_min += waiting
                        wait_min += waiting
                    time_min += waypoint.service_minutes
                    service_min += waypoint.service_minutes
                    delivered += waypoint.demand
                    remaining_load = max(0.0, remaining_load - waypoint.demand)
                    events.append(StopEvent(
                        node_id=waypoint.id, kind="customer", arrival_min=arrival_time,
                        departure_min=time_min, battery_arrival_kwh=battery,
                        battery_departure_kwh=battery, load_after=delivered
                    ))
                elif waypoint.kind == "depot":
                    events.append(StopEvent(
                        node_id=waypoint.id, kind="depot_return", arrival_min=time_min,
                        departure_min=time_min, battery_arrival_kwh=battery,
                        battery_departure_kwh=battery, load_after=delivered
                    ))
                current = waypoint
                current_idx = wp_idx

        if time_min > vehicle.max_route_minutes + 1e-8:
            return Evaluation(False, reason="maximum route duration exceeded")

        metrics = RouteMetrics(
            vehicle_id=vehicle.id,
            customer_order=list(customer_order),
            distance_km=distance_km,
            drive_minutes=drive_min,
            charging_minutes=charge_min,
            waiting_minutes=wait_min,
            service_minutes=service_min,
            finish_minutes=time_min,
            energy_used_kwh=energy_used,
            load=load,
            events=events,
        )
        return Evaluation(True, metrics=metrics)

    # ------------------------------------------------------------------
    # Strict Physical & Mathematical Feasibility Auditor
    # ------------------------------------------------------------------
    def verify_strict(self, vehicle: Vehicle, metrics: RouteMetrics, tol: float = 1e-5) -> tuple[bool, list[str]]:
        """Independently verify every physical & mathematical invariant of a route."""
        violations: list[str] = []
        if not metrics.customer_order:
            return True, violations
        if metrics.load > vehicle.capacity + tol:
            violations.append(f"capacity exceeded: {metrics.load} > {vehicle.capacity}")
        if metrics.finish_minutes > vehicle.max_route_minutes + tol:
            violations.append(f"max_route_minutes exceeded: {metrics.finish_minutes} > {vehicle.max_route_minutes}")
        if not metrics.events:
            violations.append("missing events trace")
            return False, violations
        if metrics.events[0].kind != "depot" or metrics.events[-1].kind != "depot_return":
            violations.append("route must start at depot and end at depot_return")

        delivered = 0.0
        remaining = metrics.load
        calc_dist = 0.0
        calc_energy = 0.0
        prev_ev = metrics.events[0]
        prev_idx = self.node_to_idx[prev_ev.node_id]
        if prev_ev.battery_departure_kwh > vehicle.battery_kwh + tol:
            violations.append("initial battery exceeds capacity")

        for ev in metrics.events[1:]:
            if ev.node_id not in self.node_to_idx:
                violations.append(f"unknown node in events: {ev.node_id}")
                continue
            cur_idx = self.node_to_idx[ev.node_id]
            node = self.all_nodes[cur_idx]
            leg_km = float(self.dist_matrix[prev_idx, cur_idx])
            leg_min = (leg_km / vehicle.speed_kmph) * 60.0
            leg_kwh = self.leg_energy_kwh(prev_idx, cur_idx, remaining, vehicle)
            calc_dist += leg_km
            calc_energy += leg_kwh

            if abs((prev_ev.departure_min + leg_min) - ev.arrival_min) > 1e-3:
                violations.append(f"time discontinuity {prev_ev.node_id}->{ev.node_id}")
            if abs((prev_ev.battery_departure_kwh - leg_kwh) - ev.battery_arrival_kwh) > 1e-3:
                violations.append(f"energy conservation error {prev_ev.node_id}->{ev.node_id}")
            if ev.battery_arrival_kwh < vehicle.reserve_kwh - tol:
                violations.append(f"battery reserve violated at {ev.node_id}: {ev.battery_arrival_kwh}")

            if ev.kind == "customer":
                if ev.arrival_min > node.due_time + tol:
                    violations.append(f"late arrival at {ev.node_id}: {ev.arrival_min} > {node.due_time}")
                expected_dep = max(ev.arrival_min, node.ready_time) + node.service_minutes
                if abs(ev.departure_min - expected_dep) > 1e-3:
                    violations.append(f"service timing mismatch at {ev.node_id}")
                delivered += node.demand
                remaining = max(0.0, remaining - node.demand)
                if abs(ev.load_after - delivered) > 1e-3:
                    violations.append(f"load mismatch at {ev.node_id}")
            elif ev.kind == "charge":
                expected_chg = self.charging_duration_minutes(
                    ev.battery_arrival_kwh, ev.battery_departure_kwh, node, vehicle
                )
                if abs((ev.departure_min - ev.arrival_min) - expected_chg) > 1e-3:
                    violations.append(f"charging curve mismatch at {ev.node_id}")
                if ev.battery_departure_kwh > vehicle.battery_kwh + tol:
                    violations.append(f"overcharged at {ev.node_id}")

            prev_ev = ev
            prev_idx = cur_idx

        if abs(calc_dist - metrics.distance_km) > 1e-3:
            violations.append(f"distance mismatch: calc={calc_dist} vs reported={metrics.distance_km}")
        if abs(calc_energy - metrics.energy_used_kwh) > 1e-3:
            violations.append(f"energy mismatch: calc={calc_energy} vs reported={metrics.energy_used_kwh}")
        if abs(delivered - metrics.load) > 1e-3:
            violations.append(f"total load mismatch: calc={delivered} vs reported={metrics.load}")

        return len(violations) == 0, violations

    def verify_solution_strict(self, result: SolveResult, tol: float = 1e-5) -> tuple[bool, list[str]]:
        """Verify an entire SolveResult for customer coverage and route-level physics."""
        violations: list[str] = []
        seen: list[str] = []
        for vid, rmetrics in result.routes.items():
            if vid not in self._vehicle_by_id:
                violations.append(f"unknown vehicle in result: {vid}")
                continue
            ok, route_viols = self.verify_strict(self._vehicle_by_id[vid], rmetrics, tol=tol)
            if not ok:
                violations.extend(f"[{vid}] {v}" for v in route_viols)
            seen.extend(rmetrics.customer_order)

        if len(seen) != len(set(seen)):
            violations.append("duplicate customer assignment across routes")
        expected = {c.id for c in self.problem.customers}
        covered = set(seen) | set(result.unassigned_customers)
        if covered != expected:
            violations.append(f"coverage mismatch: missing={sorted(expected - covered)} extra={sorted(covered - expected)}")
        return len(violations) == 0, violations
