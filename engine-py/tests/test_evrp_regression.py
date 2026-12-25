from pathlib import Path

from neusolver.verticals.evrp.io import load_problem
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig


ROOT = Path(__file__).resolve().parents[1]


def test_demo_serves_every_customer_and_respects_route_constraints():
    problem = load_problem(ROOT / "examples" / "evrptw_demo.json")
    result = EVRPTWSolver(problem, SolverConfig(iterations=80, seed=4)).solve()
    assert result.status == "FEASIBLE"
    assert result.unassigned_customers == []
    assigned = [customer for route in result.routes.values() for customer in route.customer_order]
    assert sorted(assigned) == sorted(customer.id for customer in problem.customers)
    for vehicle_id, route in result.routes.items():
        vehicle = next(v for v in problem.vehicles if v.id == vehicle_id)
        assert route.load <= vehicle.capacity
        assert route.finish_minutes <= vehicle.max_route_minutes
        assert all(event.battery_arrival_kwh >= vehicle.reserve_kwh - 1e-8 for event in route.events)


def test_same_seed_is_reproducible():
    problem = load_problem(ROOT / "examples" / "evrptw_demo.json")
    config = SolverConfig(iterations=40, seed=123)
    first = EVRPTWSolver(problem, config).solve()
    second = EVRPTWSolver(problem, config).solve()
    assert first.objective_km_equivalent == second.objective_km_equivalent
    assert {k: v.customer_order for k, v in first.routes.items()} == {
        k: v.customer_order for k, v in second.routes.items()
    }


def test_vehicle_uses_charger_when_direct_customer_leg_would_leave_no_escape():
    from neusolver.verticals.evrp.models import Node, Problem, Vehicle

    depot = Node("D", 0, 0, kind="depot")
    customer = Node("C", 10, 0, demand=1, due_time=300)
    station = Node("S", 8, 0, kind="station", charging_power_kw=60)
    vehicle = Vehicle(
        id="EV", capacity=2, battery_kwh=12, initial_charge_kwh=12,
        reserve_kwh=1, consumption_kwh_per_km=1, speed_kmph=60,
        max_route_minutes=300,
    )
    problem = Problem(depot=depot, customers=(customer,), stations=(station,), vehicles=(vehicle,), road_factor=1)
    result = EVRPTWSolver(problem, SolverConfig(iterations=0, local_search=False)).solve()
    route = result.routes["EV"]
    assert result.status == "FEASIBLE"
    assert sum(event.kind == "charge" for event in route.events) >= 2
    assert route.events[-1].node_id == "D"
    assert route.events[-1].battery_arrival_kwh >= vehicle.reserve_kwh
