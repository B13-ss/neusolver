"""Independent physical and mathematical feasibility auditor for EVRPTW-NL.

Deliberately avoids sharing cached feasibility flags, REF arrays, distance matrices,
or charging pathfinders with ``RouteEvaluator`` or ``EVRPTWSolver``. Every metric is
recomputed from first principles directly from ``Problem``, ``Node``, and ``Vehicle``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .models import Node, Problem, RouteMetrics, SolveResult, Vehicle, cc_cv_charging_minutes


@dataclass(slots=True)
class AuditReport:
    feasible: bool
    violations: list[str] = field(default_factory=list)
    recomputed_distance_km: float = 0.0
    recomputed_energy_kwh: float = 0.0
    vehicles_checked: int = 0
    customers_served: int = 0


def _raw_distance_km(a: Node, b: Node, road_factor: float) -> float:
    return math.hypot(a.x - b.x, a.y - b.y) * road_factor


def _raw_leg_energy_kwh(a: Node, b: Node, remaining_load: float, vehicle: Vehicle, road_factor: float) -> float:
    km = _raw_distance_km(a, b, road_factor)
    if km <= 0.0:
        return 0.0
    base = km * vehicle.consumption_kwh_per_km
    if vehicle.energy_load_factor <= 0.0:
        return base
    load_ratio = max(0.0, min(1.5, remaining_load / vehicle.capacity))
    load_mult = 1.0 + vehicle.energy_load_factor * load_ratio
    horiz_m = max(km * 1000.0, 1.0)
    delta_h_m = b.elevation_m - a.elevation_m
    total_mass_kg = vehicle.curb_weight_kg + max(0.0, remaining_load) * vehicle.load_weight_kg_per_unit
    if delta_h_m >= 0.0:
        grade_kwh = (total_mass_kg * 9.81 * delta_h_m) / (3.6e6 * 0.85)
    else:
        grade_kwh = (total_mass_kg * 9.81 * delta_h_m * 0.35) / 3.6e6
    return max(0.05 * base, base * load_mult + grade_kwh)


def audit_route(
    problem: Problem,
    vehicle: Vehicle,
    metrics: RouteMetrics,
    tol: float = 1e-5,
) -> tuple[bool, list[str], float, float]:
    """Independently verify a single route from first principles."""
    violations: list[str] = []
    if not metrics.customer_order:
        return True, violations, 0.0, 0.0

    node_map: dict[str, Node] = {problem.depot.id: problem.depot}
    for n in problem.customers:
        node_map[n.id] = n
    for s in problem.stations:
        node_map[s.id] = s

    # Customer list validity
    if len(metrics.customer_order) != len(set(metrics.customer_order)):
        violations.append("duplicate customer inside customer_order")
    cust_ids = {c.id for c in problem.customers}
    for cid in metrics.customer_order:
        if cid not in cust_ids:
            violations.append(f"unknown customer in customer_order: {cid}")

    total_load = sum(node_map[cid].demand for cid in metrics.customer_order if cid in node_map)
    if total_load > vehicle.capacity + tol:
        violations.append(f"capacity exceeded: {total_load:.6f} > {vehicle.capacity:.6f}")

    if not metrics.events:
        violations.append("missing StopEvent trace")
        return False, violations, 0.0, 0.0

    if metrics.events[0].node_id != problem.depot.id or metrics.events[0].kind != "depot":
        violations.append("route must begin at depot")
    if metrics.events[-1].node_id != problem.depot.id or metrics.events[-1].kind != "depot_return":
        violations.append("route must end at depot_return")

    ev0 = metrics.events[0]
    if abs(ev0.battery_departure_kwh - vehicle.initial_charge_kwh) > 1e-3:
        violations.append("depot departure battery does not match initial_charge_kwh")
    if ev0.battery_departure_kwh > vehicle.battery_kwh + tol:
        violations.append("initial battery exceeds battery_kwh")

    prev_ev = ev0
    prev_node = node_map.get(ev0.node_id)
    delivered = 0.0
    remaining = total_load
    calc_dist = 0.0
    calc_energy = 0.0
    visited_customers: list[str] = []

    for ev in metrics.events[1:]:
        node = node_map.get(ev.node_id)
        if node is None or prev_node is None:
            violations.append(f"unknown node in event trace: {ev.node_id}")
            prev_ev = ev
            prev_node = node
            continue

        leg_km = _raw_distance_km(prev_node, node, problem.road_factor)
        leg_min = (leg_km / vehicle.speed_kmph) * 60.0
        leg_kwh = _raw_leg_energy_kwh(prev_node, node, remaining, vehicle, problem.road_factor)
        calc_dist += leg_km
        calc_energy += leg_kwh

        if abs((prev_ev.departure_min + leg_min) - ev.arrival_min) > 1e-3:
            violations.append(f"travel-time continuity error {prev_ev.node_id}->{ev.node_id}")
        if abs((prev_ev.battery_departure_kwh - leg_kwh) - ev.battery_arrival_kwh) > 1e-3:
            violations.append(f"energy conservation error {prev_ev.node_id}->{ev.node_id}")
        if ev.battery_arrival_kwh < vehicle.reserve_kwh - tol:
            violations.append(
                f"SoC below reserve at {ev.node_id}: {ev.battery_arrival_kwh:.6f} < {vehicle.reserve_kwh:.6f}"
            )
        if ev.battery_departure_kwh > vehicle.battery_kwh + tol:
            violations.append(f"battery overcharged at {ev.node_id}")

        if ev.kind == "customer":
            visited_customers.append(ev.node_id)
            if ev.arrival_min > node.due_time + tol:
                violations.append(f"time window violated at {ev.node_id}: {ev.arrival_min:.4f} > {node.due_time:.4f}")
            expected_dep = max(ev.arrival_min, node.ready_time) + node.service_minutes
            if abs(ev.departure_min - expected_dep) > 1e-3:
                violations.append(f"service/waiting duration mismatch at {ev.node_id}")
            delivered += node.demand
            remaining = max(0.0, remaining - node.demand)
            if abs(ev.load_after - delivered) > 1e-3:
                violations.append(f"cumulative load mismatch at {ev.node_id}")
        elif ev.kind == "charge":
            if node.kind != "station" or node.charging_power_kw is None:
                violations.append(f"charge event at non-station node {ev.node_id}")
            else:
                expected_chg = cc_cv_charging_minutes(
                    ev.battery_arrival_kwh,
                    ev.battery_departure_kwh,
                    vehicle.battery_kwh,
                    node.charging_power_kw,
                    vehicle.charging_curve,
                )
                if abs((ev.departure_min - ev.arrival_min) - expected_chg) > 1e-3:
                    violations.append(f"CC-CV charging duration mismatch at {ev.node_id}")
        elif ev.kind == "depot_return":
            if ev.arrival_min > vehicle.max_route_minutes + tol:
                violations.append(
                    f"max_route_minutes exceeded: {ev.arrival_min:.4f} > {vehicle.max_route_minutes:.4f}"
                )

        prev_ev = ev
        prev_node = node

    if visited_customers != metrics.customer_order:
        violations.append("customer sequence in StopEvents does not match customer_order")
    if abs(calc_dist - metrics.distance_km) > 1e-3:
        violations.append(f"distance mismatch: audit={calc_dist:.4f} vs reported={metrics.distance_km:.4f}")
    if abs(calc_energy - metrics.energy_used_kwh) > 1e-3:
        violations.append(f"energy mismatch: audit={calc_energy:.4f} vs reported={metrics.energy_used_kwh:.4f}")
    if abs(delivered - metrics.load) > 1e-3:
        violations.append(f"load mismatch: audit={delivered:.4f} vs reported={metrics.load:.4f}")
    if abs(prev_ev.arrival_min - metrics.finish_minutes) > 1e-3:
        violations.append("finish_minutes mismatch with final depot arrival")

    return len(violations) == 0, violations, calc_dist, calc_energy


def audit_solution(problem: Problem, result: SolveResult, tol: float = 1e-5) -> AuditReport:
    """Independently audit an entire ``SolveResult`` without sharing solver state."""
    veh_map = {v.id: v for v in problem.vehicles}
    all_violations: list[str] = []
    seen_customers: list[str] = []
    total_dist = 0.0
    total_energy = 0.0

    for vid, rmetrics in result.routes.items():
        if vid not in veh_map:
            all_violations.append(f"unknown vehicle in result: {vid}")
            continue
        ok, r_viols, r_dist, r_energy = audit_route(problem, veh_map[vid], rmetrics, tol=tol)
        if not ok:
            all_violations.extend(f"[{vid}] {msg}" for msg in r_viols)
        seen_customers.extend(rmetrics.customer_order)
        total_dist += r_dist
        total_energy += r_energy

    if len(seen_customers) != len(set(seen_customers)):
        all_violations.append("duplicate customer assigned across multiple routes")

    expected = {c.id for c in problem.customers}
    covered = set(seen_customers) | set(result.unassigned_customers)
    if covered != expected:
        all_violations.append(
            f"coverage mismatch: missing={sorted(expected - covered)} extra={sorted(covered - expected)}"
        )

    return AuditReport(
        feasible=len(all_violations) == 0,
        violations=all_violations,
        recomputed_distance_km=total_dist,
        recomputed_energy_kwh=total_energy,
        vehicles_checked=len(result.routes),
        customers_served=len(seen_customers),
    )
