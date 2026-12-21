from pathlib import Path
from neusolver.verticals.evrp.io import load_problem
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig

ROOT = Path(__file__).resolve().parents[1]


def test_demo_evrp_serves_all_customers():
    problem = load_problem(ROOT / "examples" / "evrptw_demo.json")
    result = EVRPTWSolver(problem, SolverConfig(iterations=80, seed=4)).solve()
    assert result.status == "FEASIBLE"
    assert result.unassigned_customers == []
    assigned = [c for route in result.routes.values() for c in route.customer_order]
    assert sorted(assigned) == sorted(c.id for c in problem.customers)
