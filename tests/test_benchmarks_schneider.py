from neusolver.verticals.evrp.benchmarks import (
    make_synthetic_schneider_instance,
    parse_schneider_text,
    run_benchmark_suite,
)
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig


def test_schneider_parser_reads_standard_format():
    sample = """StringID Type x y demand ReadyTime DueDate ServiceTime
D0 d 40.0 50.0 0.0 0.0 1236.0 0.0
S0 f 35.0 45.0 0.0 0.0 1236.0 0.0
C1 c 42.0 51.0 10.0 10.0 200.0 15.0
C2 c 38.0 48.0 15.0 20.0 300.0 15.0
Q Vehicle fuel tank capacity /77.75/
C Vehicle load capacity /200.0/
r fuel consumption rate /1.0/
g inverse refueling rate /3.47/
v average Velocity /1.0/
"""
    prob = parse_schneider_text(sample, instance_name="tiny_schneider")
    assert prob.depot.id == "D0"
    assert len(prob.stations) == 1
    assert len(prob.customers) == 2
    assert abs(prob.vehicles[0].battery_kwh - 77.75) < 1e-6
    assert abs(prob.vehicles[0].capacity - 200.0) < 1e-6
    solver = EVRPTWSolver(prob, SolverConfig(iterations=15, seed=7))
    res = solver.solve()
    ok, viols = solver.evaluator.verify_solution_strict(res)
    assert res.status == "FEASIBLE"
    assert ok, viols


def test_schneider_benchmark_suite_passes_strict_verification():
    rows = run_benchmark_suite(iterations=30, seed=17)
    assert len(rows) == 4
    for row in rows:
        assert row["status"] == "FEASIBLE", row
        assert row["strict_feasible"] is True, row["violations"]
        assert row["gap_pct"] is not None and row["gap_pct"] >= 0.0
