from __future__ import annotations

import random
from pathlib import Path

from neusolver.verticals.evrp.auditor import audit_solution
from neusolver.verticals.evrp.io import load_problem
from neusolver.verticals.evrp.models import Node, Problem, Vehicle
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig

ROOT = Path(__file__).resolve().parents[1]


def _make_150_customer_instance(seed: int = 150) -> Problem:
    rng = random.Random(seed)
    depot = Node("D0", 0.0, 0.0, kind="depot", ready_time=0.0, due_time=1200.0)
    stations = tuple(
        Node(f"S{i}", rng.uniform(-18, 18), rng.uniform(-18, 18), kind="station", charging_power_kw=60.0)
        for i in range(8)
    )
    customers = tuple(
        Node(
            f"C{i}",
            rng.uniform(-22, 22),
            rng.uniform(-22, 22),
            demand=rng.randint(1, 3),
            ready_time=rng.uniform(0, 240),
            due_time=rng.uniform(400, 1050),
            service_minutes=8.0,
        )
        for i in range(150)
    )
    vehicles = tuple(
        Vehicle(
            id=f"EV_{i}",
            capacity=22.0,
            battery_kwh=65.0,
            initial_charge_kwh=65.0,
            reserve_kwh=5.0,
            consumption_kwh_per_km=0.4,
            speed_kmph=45.0,
            max_route_minutes=1200.0,
            fixed_cost_km=25.0,
        )
        for i in range(20)
    )
    return Problem(depot=depot, customers=customers, stations=stations, vehicles=vehicles, road_factor=1.15)


def test_distilled_engine_demo_and_150_customers():
    cases = [
        ("evrptw_demo.json", load_problem(ROOT / "examples" / "evrptw_demo.json"), 100),
        ("synthetic_150c", _make_150_customer_instance(seed=150), 15),
    ]
    for name, problem, iters in cases:
        base_cfg = SolverConfig(
            iterations=iters,
            seed=17,
            use_neural_guidance=False,
            use_polymerase_engine=False,
            use_set_partitioning=False,
            use_gls=False,
            use_granular_search=False,
        )
        up_cfg = SolverConfig(
            iterations=iters,
            seed=17,
            use_neural_guidance=True,
            use_polymerase_engine=True,
            polymerase_swarm_size=256,
            use_set_partitioning=True,
            use_gls=True,
            use_granular_search=True,
        )
        base_res = EVRPTWSolver(problem, base_cfg).solve()
        up_res = EVRPTWSolver(problem, up_cfg).solve()

        assert base_res.status == "FEASIBLE"
        assert up_res.status == "FEASIBLE"
        rep_up = audit_solution(problem, up_res)
        assert rep_up.feasible, rep_up.violations

        print(
            f"[BENCH {name}] "
            f"BASE: cost={base_res.objective_km_equivalent:.3f}, veh={base_res.vehicles_used}, "
            f"gap={base_res.metadata['global_optimality_gap_pct']:.2f}%, t={base_res.runtime_seconds*1000:.1f}ms | "
            f"UPGRADED: cost={up_res.objective_km_equivalent:.3f}, veh={up_res.vehicles_used}, "
            f"gap={up_res.metadata['global_optimality_gap_pct']:.2f}%, t={up_res.runtime_seconds*1000:.1f}ms, "
            f"gls_updates={up_res.metadata['gls_penalty_updates']}"
        )
