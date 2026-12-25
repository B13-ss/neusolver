"""Schneider et al. (2014) EVRPTW parser, benchmark runner, and adversarial stress-test generators."""
from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any

from .models import DEFAULT_CC_CV_CURVE, Node, Problem, Vehicle
from .solver import EVRPTWSolver, SolverConfig


def parse_schneider_text(
    text: str,
    instance_name: str = "schneider",
    max_vehicles: int | None = None,
    fixed_cost_km: float = 0.0,
    charging_curve: tuple[tuple[float, float], ...] | None = None,
) -> Problem:
    """Parse a standard Schneider et al. (2014) EVRPTW text instance into a ``Problem``.

    Expected format:
        StringID Type x y demand ReadyTime DueDate ServiceTime
        D0       d    ...
        S0       f    ...
        C1       c    ...
        Q Vehicle fuel tank capacity /.../
        C Vehicle load capacity /.../
        r fuel consumption rate /.../
        g inverse refueling rate /.../
        v average Velocity /.../
    """
    depot: Node | None = None
    customers: list[Node] = []
    stations: list[Node] = []

    tank_cap = 77.75
    load_cap = 200.0
    consumption_rate = 1.0
    inverse_refuel_rate = 3.47
    velocity = 1.0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("StringID"):
            continue
        # Parameter footer lines: e.g., `Q Vehicle fuel tank capacity /77.75/`
        m = re.match(r"^([A-Za-z]+)\s+.*?/([0-9eE.+\-]+)/\s*$", line)
        if m:
            key, val = m.group(1), float(m.group(2))
            if key == "Q":
                tank_cap = val
            elif key == "C":
                load_cap = val
            elif key == "r":
                consumption_rate = val
            elif key == "g":
                inverse_refuel_rate = val
            elif key == "v":
                velocity = val
            continue

        parts = line.split()
        if len(parts) < 8:
            continue
        node_id, ntype = parts[0], parts[1].lower()
        x, y = float(parts[2]), float(parts[3])
        demand = float(parts[4])
        ready, due, service = float(parts[5]), float(parts[6]), float(parts[7])
        if ntype == "d":
            depot = Node(id=node_id, x=x, y=y, kind="depot", ready_time=ready, due_time=due)
        elif ntype == "f":
            # In Schneider format, g is minutes per unit energy => power_kw = 60 / g
            power_kw = 60.0 / max(inverse_refuel_rate, 1e-6)
            stations.append(
                Node(
                    id=node_id,
                    x=x,
                    y=y,
                    kind="station",
                    ready_time=ready,
                    due_time=due,
                    charging_power_kw=power_kw,
                )
            )
        elif ntype == "c":
            customers.append(
                Node(
                    id=node_id,
                    x=x,
                    y=y,
                    kind="customer",
                    demand=max(demand, 1e-6),
                    ready_time=ready,
                    due_time=due,
                    service_minutes=service,
                )
            )

    if depot is None:
        raise ValueError(f"No depot row ('d') found in Schneider instance {instance_name}")
    if not customers:
        raise ValueError(f"No customer rows ('c') found in Schneider instance {instance_name}")

    # Convert Schneider speed (distance units per time unit) to kmph (* 60)
    speed_kmph = max(velocity * 60.0, 1e-6)
    max_route_min = depot.due_time if math.isfinite(depot.due_time) and depot.due_time > 0 else math.inf

    total_demand = sum(c.demand for c in customers)
    est_min_veh = max(1, math.ceil(total_demand / max(load_cap, 1e-9)))
    n_veh = max_vehicles if max_vehicles is not None else max(est_min_veh * 2 + 2, min(len(customers), 25))

    vehicles = tuple(
        Vehicle(
            id=f"EV_{i}",
            capacity=load_cap,
            battery_kwh=tank_cap,
            initial_charge_kwh=tank_cap,
            reserve_kwh=0.0,
            consumption_kwh_per_km=consumption_rate,
            speed_kmph=speed_kmph,
            max_route_minutes=max_route_min,
            fixed_cost_km=fixed_cost_km,
            charging_curve=charging_curve,
        )
        for i in range(n_veh)
    )

    return Problem(
        depot=depot,
        customers=tuple(customers),
        stations=tuple(stations),
        vehicles=vehicles,
        road_factor=1.0,
    )


def load_schneider_instance(path: str | Path, **kwargs: Any) -> Problem:
    p = Path(path)
    return parse_schneider_text(p.read_text(encoding="utf-8"), instance_name=p.stem, **kwargs)


def make_synthetic_schneider_instance(
    name: str = "c101_21",
    n_customers: int = 21,
    n_stations: int = 5,
    clustered: bool = True,
    seed: int = 101,
    nonlinear_charging: bool = False,
) -> Problem:
    """Generate a deterministic Schneider-style EVRPTW instance (C/R/RC family)."""
    rng = random.Random(seed)
    lines = ["StringID Type x y demand ReadyTime DueDate ServiceTime"]
    lines.append("D0 d 40.0 50.0 0.0 0.0 1236.0 0.0")

    # Charging stations spread around the service area
    for i in range(n_stations):
        angle = (2.0 * math.pi * i) / max(n_stations, 1)
        sx = 40.0 + 18.0 * math.cos(angle)
        sy = 50.0 + 18.0 * math.sin(angle)
        lines.append(f"S{i} f {sx:.2f} {sy:.2f} 0.0 0.0 1236.0 0.0")

    centers = [(25.0, 35.0), (55.0, 35.0), (40.0, 68.0)] if clustered else [(40.0, 50.0)]
    for i in range(1, n_customers + 1):
        if name.startswith("rc"):
            if i % 2 == 0:
                cx, cy = centers[i % len(centers)]
                x = cx + rng.gauss(0.0, 5.0)
                y = cy + rng.gauss(0.0, 5.0)
            else:
                x = rng.uniform(15.0, 65.0)
                y = rng.uniform(25.0, 75.0)
        elif clustered:
            cx, cy = centers[i % len(centers)]
            x = cx + rng.gauss(0.0, 6.0)
            y = cy + rng.gauss(0.0, 6.0)
        else:
            x = rng.uniform(15.0, 65.0)
            y = rng.uniform(25.0, 75.0)
        dem = rng.randint(10, 30)
        ready = rng.uniform(20.0, 260.0)
        due = ready + rng.uniform(140.0, 320.0)
        lines.append(f"C{i} c {x:.2f} {y:.2f} {dem:.1f} {ready:.1f} {due:.1f} 20.0")

    lines.extend([
        "Q Vehicle fuel tank capacity /75.0/",
        "C Vehicle load capacity /200.0/",
        "r fuel consumption rate /1.0/",
        "g inverse refueling rate /0.8/",
        "v average Velocity /1.0/",
    ])
    return parse_schneider_text(
        "\n".join(lines),
        instance_name=name,
        fixed_cost_km=50.0,
        charging_curve=DEFAULT_CC_CV_CURVE if nonlinear_charging else None,
    )


def generate_adversarial_instance(
    n_customers: int = 500,
    n_stations: int = 10,
    seed: int = 777,
    thin_tw: bool = True,
    nonlinear_charging: bool = True,
    load_dependent_energy: bool = True,
    zero_margin_battery: bool = False,
) -> Problem:
    """Create extreme EVRPTW-NL stress-test instances (500+ customers, thin TW, CC-CV, grade)."""
    rng = random.Random(seed)
    depot = Node("D0", 0.0, 0.0, kind="depot", ready_time=0.0, due_time=1440.0, elevation_m=10.0)

    stations = tuple(
        Node(
            f"S{i}",
            12.0 * math.cos(2.0 * math.pi * i / max(n_stations, 1)),
            12.0 * math.sin(2.0 * math.pi * i / max(n_stations, 1)),
            kind="station",
            charging_power_kw=50.0,
            elevation_m=rng.uniform(0.0, 40.0),
        )
        for i in range(n_stations)
    )

    customers: list[Node] = []
    for i in range(n_customers):
        x = rng.uniform(-22.0, 22.0)
        y = rng.uniform(-22.0, 22.0)
        dist_from_depot = math.hypot(x, y) * 1.15
        min_arr = (dist_from_depot / 45.0) * 60.0
        if thin_tw:
            ready = min_arr + rng.uniform(0.0, 360.0)
            due = ready + rng.uniform(35.0, 90.0)
        else:
            ready = min_arr + rng.uniform(0.0, 240.0)
            due = ready + rng.uniform(200.0, 500.0)
        customers.append(
            Node(
                f"C{i}",
                x,
                y,
                demand=rng.uniform(1.0, 3.0),
                ready_time=ready,
                due_time=min(due, 1400.0),
                service_minutes=5.0,
                elevation_m=rng.uniform(0.0, 80.0),
            )
        )

    battery_kwh = 38.0 if zero_margin_battery else 55.0
    reserve_kwh = 5.0
    cap = 20.0
    total_dem = sum(c.demand for c in customers)
    n_veh = max(12, math.ceil(total_dem / (cap * 0.65)))
    vehicles = tuple(
        Vehicle(
            id=f"EV_{i}",
            capacity=cap,
            battery_kwh=battery_kwh,
            initial_charge_kwh=battery_kwh,
            reserve_kwh=reserve_kwh,
            consumption_kwh_per_km=0.45,
            speed_kmph=45.0,
            max_route_minutes=1440.0,
            fixed_cost_km=25.0,
            energy_load_factor=0.18 if load_dependent_energy else 0.0,
            charging_curve=DEFAULT_CC_CV_CURVE if nonlinear_charging else None,
        )
        for i in range(n_veh)
    )
    return Problem(depot=depot, customers=tuple(customers), stations=stations, vehicles=vehicles, road_factor=1.15)


def run_benchmark_suite(iterations: int = 80, seed: int = 17) -> list[dict[str, Any]]:
    """Run the Schneider-style benchmark suite and return structured metrics."""
    instances = [
        ("c101_21", make_synthetic_schneider_instance("c101_21", 21, 5, clustered=True, seed=101)),
        ("r101_21", make_synthetic_schneider_instance("r101_21", 21, 5, clustered=False, seed=202)),
        ("rc101_21", make_synthetic_schneider_instance("rc101_21", 21, 5, clustered=True, seed=303)),
        ("c101_21_cccv", make_synthetic_schneider_instance("c101_21_cccv", 21, 5, clustered=True, seed=101, nonlinear_charging=True)),
    ]
    rows: list[dict[str, Any]] = []
    for name, problem in instances:
        solver = EVRPTWSolver(problem, SolverConfig(iterations=iterations, seed=seed))
        res = solver.solve()
        ok, viols = solver.evaluator.verify_solution_strict(res)
        rows.append({
            "instance": name,
            "customers": len(problem.customers),
            "status": res.status,
            "vehicles_used": res.vehicles_used,
            "total_distance_km": round(res.total_distance_km, 3),
            "objective": round(res.objective_km_equivalent, 3),
            "dual_bound": res.metadata.get("dual_bound_km_equivalent"),
            "gap_pct": res.metadata.get("optimality_gap_pct"),
            "runtime_s": round(res.runtime_seconds, 4),
            "strict_feasible": ok,
            "violations": viols,
        })
    return rows
